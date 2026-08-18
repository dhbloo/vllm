# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import Any, cast

from vllm.config import VllmConfig
from vllm.entrypoints.chat_utils import (
    ChatCompletionMessageParam,
    ConversationMessage,
    parse_chat_messages,
    parse_chat_messages_async,
)
from vllm.exceptions import VLLMValidationError
from vllm.multimodal.media.connector import merge_media_io_kwargs
from vllm.tokenizers.hf import HfTokenizer
from vllm.utils.async_utils import make_async

from .base import BaseRenderer
from .inputs import DictPrompt
from .inputs.preprocess import parse_dec_only_prompt
from .params import ChatParams

# Keep the original image mode (including the alpha channel) for K3 instead of
# flattening images onto a background color. Server-level (--media-io-kwargs)
# and request-level media_io_kwargs still take precedence over this default.
_K3_MEDIA_IO_DEFAULTS: dict[str, dict[str, Any]] = {"image": {"image_mode": None}}
_K3_THINKING_EFFORTS = ("low", "high", "max")
_K3_PARTIAL_RESPONSE_SUFFIX = (
    "<|close|>response<|sep|><|close|>message<|sep|><|end_of_msg|>"
)


def _merge_k3_media_io_kwargs(
    media_io_kwargs: dict[str, dict[str, Any]] | None,
) -> dict[str, dict[str, Any]] | None:
    return merge_media_io_kwargs(_K3_MEDIA_IO_DEFAULTS, media_io_kwargs)


def _convert_developer_to_system(
    conversation: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Normalize system/developer messages for K3's tool declaration format."""
    converted: list[dict[str, Any]] = []
    for message in conversation:
        role = message.get("role")
        if role not in ("developer", "system"):
            converted.append(message)
            continue

        content = message.get("content")
        has_content = bool(
            content
            if isinstance(content, str)
            else content is not None and content != []
        )
        tools = message.get("tools")
        if has_content and tools:
            converted.append({"role": "system", "tools": tools})
            converted.append(
                {
                    **{key: value for key, value in message.items() if key != "tools"},
                    "role": "system",
                }
            )
        else:
            converted.append(
                {**message, "role": "system"} if role == "developer" else message
            )
    return converted


def _drop_null_tool_fields(tools: Any) -> Any:
    if not isinstance(tools, list):
        return tools

    cleaned = []
    for original_tool in tools:
        if not isinstance(original_tool, dict):
            cleaned.append(original_tool)
            continue
        tool = {key: value for key, value in original_tool.items() if value is not None}
        function = tool.get("function")
        if isinstance(function, dict):
            tool["function"] = {
                key: value for key, value in function.items() if value is not None
            }
        cleaned.append(tool)
    return cleaned


def _preserve_malformed_tool_arguments(
    messages: list[ChatCompletionMessageParam],
) -> list[ChatCompletionMessageParam]:
    """Keep incomplete historical tool calls renderable instead of rejecting them."""
    preserved: list[ChatCompletionMessageParam] = []
    for message in messages:
        tool_calls = message.get("tool_calls") if isinstance(message, dict) else None
        if not isinstance(tool_calls, list):
            preserved.append(message)
            continue

        new_calls = []
        for original_call in tool_calls:
            tool_call = original_call
            if isinstance(original_call, dict):
                function = original_call.get("function")
                if isinstance(function, dict):
                    arguments = function.get("arguments")
                    if isinstance(arguments, str) and not arguments.strip():
                        tool_call = {
                            **original_call,
                            "function": {**function, "arguments": "{}"},
                        }
            new_calls.append(tool_call)
        preserved.append({**message, "tool_calls": new_calls})  # type: ignore[typeddict-item]
    return preserved


def _dump_k3_template_value(value: Any) -> Any:
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return model_dump(mode="json", exclude_none=True)

    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return to_dict()

    return value


def _apply_k3_thinking_kwargs(kwargs: dict[str, Any]) -> None:
    if (enable_thinking := kwargs.pop("enable_thinking", None)) is not None:
        kwargs.setdefault("thinking", enable_thinking)

    reasoning_effort = kwargs.pop("reasoning_effort", None)
    if reasoning_effort == "none":
        kwargs.setdefault("thinking", False)
    elif reasoning_effort is not None:
        kwargs.setdefault("thinking_effort", reasoning_effort)

    thinking_effort = kwargs.get("thinking_effort")
    if thinking_effort is not None and thinking_effort not in _K3_THINKING_EFFORTS:
        supported = ", ".join(_K3_THINKING_EFFORTS)
        raise VLLMValidationError(
            f"Kimi K3 supports thinking_effort values: {supported}",
            parameter="thinking_effort",
            value=thinking_effort,
        )


def _normalize_k3_tool_messages(
    conversation: list[ConversationMessage],
) -> list[dict[str, Any]]:
    """Reorder tool-result messages to match assistant tool_call order.

    Supports matching by ``tool_call_id`` or by the synthetic
    ``"{tool}:{zero_based_index}"`` alias. When any tool message in a
    block cannot be resolved, the whole block is left in its original
    order (graceful fallback).

    Returns a new list; caller-owned message dicts are not mutated.
    """
    normalized: list[dict[str, Any]] = []
    i = 0

    while i < len(conversation):
        message = conversation[i]
        normalized.append(dict(message))
        i += 1

        if message.get("role") != "assistant":
            continue

        tool_calls = message.get("tool_calls")
        if not tool_calls:
            continue

        # Build the lookup table from the assistant's tool_calls.
        targets_by_id: dict[str, tuple[int, str]] = {}
        for position, tool_call in enumerate(tool_calls):
            function = tool_call.get("function")
            if not isinstance(function, dict):
                continue
            name = function.get("name")
            if not isinstance(name, str) or not name:
                continue

            call_target = (position, name)
            aliases = [f"{name}:{position}"]
            if tool_call_id := tool_call.get("id"):
                aliases.insert(0, str(tool_call_id))
            for alias in aliases:
                targets_by_id.setdefault(alias, call_target)

        # Collect consecutive tool messages.
        block_start = i
        while i < len(conversation) and conversation[i].get("role") == "tool":
            i += 1
        if i == block_start:
            continue

        # Try to resolve every tool message in the block.
        resolved: list[tuple[int, int, dict[str, Any]]] = []
        for order, tool_message in enumerate(conversation[block_start:i]):
            tool_call_id = tool_message.get("tool_call_id")
            resolved_target = (
                targets_by_id.get(str(tool_call_id))
                if tool_call_id is not None
                else None
            )
            if resolved_target is None:
                normalized.extend(dict(item) for item in conversation[block_start:i])
                break

            position, name = resolved_target
            enriched = dict(tool_message)
            enriched["tool"] = name
            enriched["index"] = position + 1
            resolved.append((position, order, enriched))
        else:
            resolved.sort(key=lambda item: (item[0], item[1]))
            normalized.extend(item for _, _, item in resolved)

    return normalized


class KimiK3Renderer(BaseRenderer[HfTokenizer]):
    """Render chat prompts with Kimi K3's Python XTML encoding.

    K3 ships no Jinja chat template; its tokenizer renders messages through
    ``encoding_k3`` instead. We tokenize eagerly so the structural markers keep
    their special-token ids while user- and tool-supplied text stays ordinary.
    """

    def __init__(self, config: VllmConfig, tokenizer: HfTokenizer | None) -> None:
        super().__init__(config, tokenizer)

        self._apply_chat_template_async = make_async(
            self._apply_chat_template, executor=self._executor
        )

    def _apply_chat_template(
        self,
        conversation: list[dict[str, Any]],
        params: ChatParams,
    ) -> list[int]:
        # Tokenize eagerly: K3 encodes structural markers as special tokens and
        # user/tool text as ordinary tokens, so we cannot defer to a plain
        # re-tokenization of the rendered string downstream.
        kwargs = params.get_apply_chat_template_kwargs()
        _apply_k3_thinking_kwargs(kwargs)
        if params.tool_choice not in (None, "auto"):
            kwargs["tool_choice"] = _dump_k3_template_value(params.tool_choice)
        if params.response_format is not None:
            kwargs["response_format"] = _dump_k3_template_value(params.response_format)
        if (tools := kwargs.get("tools")) is not None:
            kwargs["tools"] = _drop_null_tool_fields(tools)
        kwargs["tokenize"] = True

        partial_message = conversation[-1] if conversation else None
        if not isinstance(partial_message, dict) or not partial_message.get("partial"):
            return self.get_tokenizer().apply_chat_template(conversation, **kwargs)

        if partial_message.get("role") != "assistant":
            raise VLLMValidationError(
                "Kimi K3 partial completion requires an assistant message.",
                parameter="messages",
            )
        if partial_message.get("tool_calls"):
            raise VLLMValidationError(
                "Kimi K3 partial completion does not support tool calls.",
                parameter="messages",
            )

        reasoning = partial_message.get("reasoning")
        content = partial_message.get("content")
        name = partial_message.get("name")
        if reasoning is not None and not isinstance(reasoning, str):
            raise VLLMValidationError(
                "Kimi K3 partial reasoning must be a string.",
                parameter="messages",
            )
        if content is not None and not isinstance(content, str):
            raise VLLMValidationError(
                "Kimi K3 partial content must be a string.",
                parameter="messages",
            )

        tokenizer = self.get_tokenizer()
        has_response_prefix = bool(content) or bool(name)
        if has_response_prefix:
            if reasoning and not kwargs.get("thinking", True):
                raise VLLMValidationError(
                    "Kimi K3 reasoning continuation requires thinking to be enabled.",
                    parameter="reasoning_effort",
                )
            kwargs["add_generation_prompt"] = False
            kwargs["continue_final_message"] = False
            token_ids = tokenizer.apply_chat_template(conversation, **kwargs)
            suffix_ids = tokenizer.encode(  # type: ignore[call-arg]
                _K3_PARTIAL_RESPONSE_SUFFIX,
                allow_special_tokens=True,
            )
            if not suffix_ids or token_ids[-len(suffix_ids) :] != suffix_ids:
                raise VLLMValidationError(
                    "Kimi K3 could not locate the partial response suffix.",
                    parameter="messages",
                )
            return token_ids[: -len(suffix_ids)]

        if reasoning:
            if not kwargs.get("thinking", True):
                raise VLLMValidationError(
                    "Kimi K3 reasoning continuation requires thinking to be enabled.",
                    parameter="reasoning_effort",
                )
            kwargs["add_generation_prompt"] = True
            kwargs["continue_final_message"] = False
            token_ids = tokenizer.apply_chat_template(conversation[:-1], **kwargs)
            prefix_ids = tokenizer.encode(  # type: ignore[call-arg]
                reasoning,
                allow_special_tokens=False,
            )
            return [*token_ids, *prefix_ids]

        raise VLLMValidationError(
            "Kimi K3 partial completion requires content, reasoning, or a name.",
            parameter="messages",
        )

    def render_messages(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        conversation, mm_data, mm_uuids = parse_chat_messages(
            _preserve_malformed_tool_arguments(messages),
            self.model_config,
            content_format="string",
            media_io_kwargs=_merge_k3_media_io_kwargs(params.media_io_kwargs),
            mm_processor_kwargs=params.mm_processor_kwargs,
            preserve_invalid_tool_call_arguments=True,
        )

        rendered_conversation = _convert_developer_to_system(
            _normalize_k3_tool_messages(conversation)
        )
        prompt = parse_dec_only_prompt(
            self._apply_chat_template(rendered_conversation, params)
        )
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids

        return cast(list[ConversationMessage], rendered_conversation), prompt

    async def render_messages_async(
        self,
        messages: list[ChatCompletionMessageParam],
        params: ChatParams,
    ) -> tuple[list[ConversationMessage], DictPrompt]:
        conversation, mm_data, mm_uuids = await parse_chat_messages_async(
            _preserve_malformed_tool_arguments(messages),
            self.model_config,
            content_format="string",
            media_io_kwargs=_merge_k3_media_io_kwargs(params.media_io_kwargs),
            mm_processor_kwargs=params.mm_processor_kwargs,
            preserve_invalid_tool_call_arguments=True,
        )

        rendered_conversation = _convert_developer_to_system(
            _normalize_k3_tool_messages(conversation)
        )
        token_ids = await self._apply_chat_template_async(rendered_conversation, params)
        prompt = parse_dec_only_prompt(token_ids)
        if mm_data is not None:
            prompt["multi_modal_data"] = mm_data
        if mm_uuids is not None:
            prompt["multi_modal_uuids"] = mm_uuids

        return cast(list[ConversationMessage], rendered_conversation), prompt
