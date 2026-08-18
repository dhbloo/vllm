# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass, field
from typing import Any

import pytest

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.exceptions import VLLMValidationError
from vllm.renderers import ChatParams
from vllm.renderers.kimi_k3 import (
    _K3_PARTIAL_RESPONSE_SUFFIX,
    KimiK3Renderer,
    _convert_developer_to_system,
    _drop_null_tool_fields,
    _merge_k3_media_io_kwargs,
    _preserve_malformed_tool_arguments,
)
from vllm.renderers.registry import RENDERER_REGISTRY
from vllm.tokenizers.registry import TokenizerRegistry


class StubTokenizer:
    """Stands in for the model's TikTokenTokenizer.

    Records the kwargs it is called with and returns fixed token ids, so tests
    can assert how the renderer drives ``apply_chat_template`` without the real
    (git-LFS) tiktoken vocabulary.
    """

    def __init__(self, token_ids: list[int]) -> None:
        self.token_ids = token_ids
        self.calls: list[dict[str, Any]] = []
        self.conversations: list[list[dict[str, Any]]] = []
        self.encoded_text: list[tuple[str, bool]] = []

    def apply_chat_template(self, conversation, **kwargs) -> list[int]:
        self.conversations.append(conversation)
        self.calls.append(kwargs)
        return list(self.token_ids)

    def encode(self, text: str, *, allow_special_tokens: bool = True) -> list[int]:
        self.encoded_text.append((text, allow_special_tokens))
        if text == _K3_PARTIAL_RESPONSE_SUFFIX:
            return [90, 91]
        return [10, 11]


@dataclass
class MockHFConfig:
    model_type: str = "kimi_k3"


@dataclass
class MockModelConfig:
    runner_type: str = "generate"
    is_multimodal_model: bool = False
    multimodal_config: Any = None
    hf_config: MockHFConfig = field(default_factory=MockHFConfig)
    allowed_local_media_path: str = ""
    allowed_media_domains: Any = None
    enable_prompt_embeds: bool = False
    renderer_num_workers: int = 1


@dataclass
class MockParallelConfig:
    _api_process_rank: int = 0


@dataclass
class MockVllmConfig:
    model_config: MockModelConfig
    parallel_config: MockParallelConfig


def _make_renderer(tokenizer: StubTokenizer) -> KimiK3Renderer:
    config = MockVllmConfig(MockModelConfig(), MockParallelConfig())
    return KimiK3Renderer(config, tokenizer)


def test_kimi_k3_registered():
    assert RENDERER_REGISTRY.load_renderer_cls("kimi_k3").__name__ == "KimiK3Renderer"
    assert (
        TokenizerRegistry.load_tokenizer_cls("kimi_k3").__name__ == "CachedHfTokenizer"
    )


def test_k3_media_io_defaults_preserve_original_mode():
    # Default: K3 keeps the original image mode (no background flattening).
    assert _merge_k3_media_io_kwargs(None) == {"image": {"image_mode": None}}

    # Server-/request-level values take precedence over the K3 default.
    assert _merge_k3_media_io_kwargs({"image": {"image_mode": "RGB"}}) == {
        "image": {"image_mode": "RGB"}
    }

    # Unrelated image kwargs are merged with the default.
    assert _merge_k3_media_io_kwargs(
        {"image": {"rgba_background_color": (0, 0, 0)}}
    ) == {"image": {"image_mode": None, "rgba_background_color": (0, 0, 0)}}


def test_apply_chat_template_forces_tokenize_and_pins_return_dict():
    tokenizer = StubTokenizer([7, 8, 9])
    renderer = _make_renderer(tokenizer)
    tools = [{"type": "function", "function": {"name": "search"}}]
    params = ChatParams(
        chat_template_kwargs={"tools": tools, "tokenize": False, "thinking": True}
    )

    token_ids = renderer._apply_chat_template(
        [{"role": "user", "content": "hi"}], params
    )

    assert token_ids == [7, 8, 9]
    kwargs = tokenizer.calls[-1]
    # tokenize is forced on even though the request asked for False, so K3 keeps
    # the special-vs-ordinary token distinction instead of re-tokenizing a string.
    assert kwargs["tokenize"] is True
    # return_dict is pinned False so we always get a flat list of ids.
    assert kwargs["return_dict"] is False
    assert kwargs["tools"] == tools
    assert kwargs["thinking"] is True


@pytest.mark.parametrize("role", ["system", "developer"])
def test_message_tools_and_content_become_ordered_system_messages(role):
    tools = [{"type": "function", "function": {"name": "search"}}]
    converted = _convert_developer_to_system(
        [{"role": role, "content": "Be concise.", "tools": tools}]
    )

    assert converted == [
        {"role": "system", "tools": tools},
        {"role": "system", "content": "Be concise."},
    ]


@pytest.mark.parametrize("role", ["system", "developer"])
def test_render_messages_keeps_message_level_tools(role):
    tokenizer = StubTokenizer([1, 2, 3])
    renderer = _make_renderer(tokenizer)
    request = ChatCompletionRequest.model_validate(
        {
            "model": "kimi-k3",
            "messages": [
                {
                    "role": role,
                    "content": "Use search.",
                    "tools": [
                        {
                            "type": "function",
                            "function": {
                                "name": "search",
                                "parameters": {"type": "object"},
                            },
                        }
                    ],
                },
                {"role": "user", "content": "Find it."},
            ],
        }
    )

    conversation, prompt = renderer.render_messages(
        request.messages,
        request.build_chat_params(None, "string"),
    )

    assert prompt == {"prompt_token_ids": [1, 2, 3]}
    assert all(message["role"] != "developer" for message in conversation)
    tool_messages = [message for message in conversation if message.get("tools")]
    assert len(tool_messages) == 1
    assert tool_messages[0]["role"] == "system"
    assert tool_messages[0]["tools"][0]["function"]["name"] == "search"
    content_messages = [
        message for message in conversation if message.get("content") == "Use search."
    ]
    assert content_messages == [{"role": "system", "content": "Use search."}]
    assert conversation.index(tool_messages[0]) < conversation.index(
        content_messages[0]
    )
    assert request.tool_choice == "auto"
    assert "tool_choice" not in tokenizer.calls[-1]


def test_drop_null_tool_fields_does_not_mutate_input():
    tools = [
        {
            "type": "function",
            "defer_loading": None,
            "function": {
                "name": "search",
                "description": None,
                "parameters": {"type": "object"},
            },
        }
    ]

    cleaned = _drop_null_tool_fields(tools)

    assert cleaned == [
        {
            "type": "function",
            "function": {"name": "search", "parameters": {"type": "object"}},
        }
    ]
    assert "defer_loading" in tools[0]
    assert "description" in tools[0]["function"]


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        ("", "{}"),
        ('{"query":', '{"query":'),
        ('{"query":"Kimi",}', '{"query":"Kimi",}'),
    ],
)
def test_preserve_malformed_historical_tool_arguments(arguments, expected):
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "search", "arguments": arguments},
                }
            ],
        }
    ]

    preserved = _preserve_malformed_tool_arguments(messages)

    assert preserved[0]["tool_calls"][0]["function"]["arguments"] == expected
    assert messages[0]["tool_calls"][0]["function"]["arguments"] == arguments


@pytest.mark.parametrize("arguments", ['{"query":', '{"query":"Kimi",}'])
def test_render_messages_preserves_malformed_tool_arguments(arguments):
    tokenizer = StubTokenizer([1, 2, 3])
    renderer = _make_renderer(tokenizer)
    request = ChatCompletionRequest.model_validate(
        {
            "model": "kimi-k3",
            "messages": [
                {"role": "user", "content": "Search for Kimi."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {
                                "name": "search",
                                "arguments": arguments,
                            },
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "call-1",
                    "content": "No result.",
                },
                {"role": "user", "content": "Continue."},
            ],
        }
    )

    conversation, prompt = renderer.render_messages(
        request.messages,
        request.build_chat_params(None, "string"),
    )

    assert prompt == {"prompt_token_ids": [1, 2, 3]}
    assert conversation[1]["tool_calls"][0]["function"]["arguments"] == arguments
    assert (
        tokenizer.conversations[-1][1]["tool_calls"][0]["function"]["arguments"]
        == arguments
    )


def _render_partial(message: dict[str, Any], token_ids: list[int]):
    tokenizer = StubTokenizer(token_ids)
    renderer = _make_renderer(tokenizer)
    request = ChatCompletionRequest.model_validate(
        {
            "model": "kimi-k3",
            "messages": [
                {"role": "user", "content": "Continue"},
                {"role": "assistant", "partial": True, **message},
            ],
        }
    )
    conversation, prompt = renderer.render_messages(
        request.messages,
        request.build_chat_params(None, "string"),
    )
    return tokenizer, conversation, prompt


def test_render_messages_continues_partial_content_prefix():
    tokenizer, conversation, prompt = _render_partial(
        {"content": "The answer begins"},
        [7, 8, 9, 90, 91],
    )

    assert prompt["prompt_token_ids"] == [7, 8, 9]
    assert tokenizer.conversations[-1] == conversation
    assert tokenizer.calls[-1]["add_generation_prompt"] is False
    assert tokenizer.calls[-1]["continue_final_message"] is False
    assert tokenizer.encoded_text == [(_K3_PARTIAL_RESPONSE_SUFFIX, True)]


def test_render_messages_continues_named_empty_response():
    tokenizer, conversation, prompt = _render_partial(
        {"name": "Kal'tsit", "content": ""},
        [7, 8, 9, 90, 91],
    )

    assert prompt["prompt_token_ids"] == [7, 8, 9]
    assert conversation[-1]["name"] == "Kal'tsit"
    assert tokenizer.conversations[-1][-1]["name"] == "Kal'tsit"


def test_render_messages_continues_reasoning_and_content_prefix():
    tokenizer, _, prompt = _render_partial(
        {
            "reasoning_content": "First inspect the constraints.",
            "content": "The answer begins",
        },
        [7, 8, 9, 90, 91],
    )

    assert prompt["prompt_token_ids"] == [7, 8, 9]
    assert tokenizer.conversations[-1][-1]["reasoning"] == (
        "First inspect the constraints."
    )


def test_render_messages_continues_partial_reasoning_prefix():
    tokenizer, conversation, prompt = _render_partial(
        {"reasoning_content": "First inspect the constraints, then", "content": ""},
        [7, 8, 9],
    )

    assert prompt["prompt_token_ids"] == [7, 8, 9, 10, 11]
    assert tokenizer.conversations[-1] == conversation[:-1]
    assert tokenizer.calls[-1]["add_generation_prompt"] is True
    assert tokenizer.encoded_text == [("First inspect the constraints, then", False)]


def test_apply_chat_template_rejects_missing_partial_response_suffix():
    with pytest.raises(VLLMValidationError, match="partial response suffix"):
        _render_partial({"content": "prefix"}, [7, 8, 9])


@pytest.mark.parametrize(
    "message",
    [
        {"content": ""},
        {
            "reasoning_content": "thinking",
            "content": "",
            "tool_calls": [
                {
                    "id": "call-1",
                    "type": "function",
                    "function": {"name": "search", "arguments": "{}"},
                }
            ],
        },
    ],
)
def test_apply_chat_template_rejects_unsupported_partial_message(message):
    with pytest.raises(VLLMValidationError):
        _render_partial(message, [7, 8, 9])


def test_apply_chat_template_translates_standard_thinking_kwargs():
    # Standard enable_thinking/reasoning_effort kwargs must be translated
    # to K3's native thinking/thinking_effort.
    tokenizer = StubTokenizer([7, 8, 9])
    renderer = _make_renderer(tokenizer)
    params = ChatParams(
        chat_template_kwargs={"enable_thinking": False, "reasoning_effort": "none"}
    )

    renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)

    kwargs = tokenizer.calls[-1]
    assert kwargs["thinking"] is False
    assert "thinking_effort" not in kwargs
    assert "enable_thinking" not in kwargs
    assert "reasoning_effort" not in kwargs


@pytest.mark.parametrize("reasoning_effort", ["low", "high", "max"])
def test_apply_chat_template_translates_supported_reasoning_effort(
    reasoning_effort: str,
):
    tokenizer = StubTokenizer([7, 8, 9])
    renderer = _make_renderer(tokenizer)
    params = ChatParams(chat_template_kwargs={"reasoning_effort": reasoning_effort})

    renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)

    kwargs = tokenizer.calls[-1]
    assert kwargs["thinking_effort"] == reasoning_effort
    assert "reasoning_effort" not in kwargs


@pytest.mark.parametrize("reasoning_effort", ["minimal", "medium", "xhigh"])
def test_apply_chat_template_rejects_unsupported_reasoning_effort(
    reasoning_effort: str,
):
    tokenizer = StubTokenizer([7, 8, 9])
    renderer = _make_renderer(tokenizer)
    params = ChatParams(chat_template_kwargs={"reasoning_effort": reasoning_effort})

    with pytest.raises(VLLMValidationError, match="thinking_effort") as exc_info:
        renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)

    assert exc_info.value.parameter == "thinking_effort"
    assert exc_info.value.value == reasoning_effort
    assert tokenizer.calls == []


def test_apply_chat_template_validates_canonical_native_thinking_effort():
    tokenizer = StubTokenizer([7, 8, 9])
    renderer = _make_renderer(tokenizer)
    params = ChatParams(
        chat_template_kwargs={
            "thinking_effort": "low",
            "reasoning_effort": "medium",
        }
    )

    renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)

    assert tokenizer.calls[-1]["thinking_effort"] == "low"


@pytest.mark.parametrize("thinking_effort", ["none", "minimal", "medium", "xhigh"])
def test_apply_chat_template_rejects_unsupported_native_thinking_effort(
    thinking_effort: str,
):
    tokenizer = StubTokenizer([7, 8, 9])
    renderer = _make_renderer(tokenizer)
    params = ChatParams(chat_template_kwargs={"thinking_effort": thinking_effort})

    with pytest.raises(VLLMValidationError, match="thinking_effort") as exc_info:
        renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)

    assert exc_info.value.parameter == "thinking_effort"
    assert exc_info.value.value == thinking_effort
    assert tokenizer.calls == []


def test_apply_chat_template_native_k3_kwargs_take_precedence():
    tokenizer = StubTokenizer([7, 8, 9])
    renderer = _make_renderer(tokenizer)
    params = ChatParams(
        chat_template_kwargs={
            "thinking": True,
            "enable_thinking": False,
            "thinking_effort": "low",
            "reasoning_effort": "high",
        }
    )

    renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)

    kwargs = tokenizer.calls[-1]
    assert kwargs["thinking"] is True
    assert kwargs["thinking_effort"] == "low"


def test_apply_chat_template_adds_k3_api_metadata():
    tokenizer = StubTokenizer([7, 8, 9])
    renderer = _make_renderer(tokenizer)
    response_format = {"type": "json_object"}
    params = ChatParams(
        tool_choice="required",
        response_format=response_format,
    )

    renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)

    kwargs = tokenizer.calls[-1]
    assert kwargs["tool_choice"] == "required"
    assert kwargs["response_format"] == response_format


def test_apply_chat_template_auto_tool_choice_keeps_template_kwarg():
    tokenizer = StubTokenizer([7, 8, 9])
    renderer = _make_renderer(tokenizer)
    params = ChatParams(
        chat_template_kwargs={"tool_choice": "required"},
        tool_choice="auto",
    )

    renderer._apply_chat_template([{"role": "user", "content": "hi"}], params)

    assert tokenizer.calls[-1]["tool_choice"] == "required"


def test_apply_chat_template_omits_tool_choice_without_tools():
    tokenizer = StubTokenizer([7, 8, 9])
    renderer = _make_renderer(tokenizer)

    renderer._apply_chat_template(
        [{"role": "user", "content": "hi"}], ChatParams(tool_choice=None)
    )

    assert "tool_choice" not in tokenizer.calls[-1]


def test_render_messages_returns_token_prompt():
    renderer = _make_renderer(StubTokenizer([1, 2, 3]))

    conversation, prompt = renderer.render_messages(
        [{"role": "user", "content": "hi"}], ChatParams()
    )

    assert prompt == {"prompt_token_ids": [1, 2, 3]}
    assert "multi_modal_data" not in prompt
    assert conversation[0]["role"] == "user"


def test_render_messages_derives_private_xtml_tool_attrs():
    tokenizer = StubTokenizer([1, 2, 3])
    renderer = _make_renderer(tokenizer)

    conversation, _ = renderer.render_messages(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "lookup:0",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"},
                    },
                    {
                        "id": "lookup:1",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"},
                    },
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "lookup:1",
                "tool": "client-supplied-name",
                "index": 99,
                "content": "second",
            },
            {
                "role": "tool",
                "tool_call_id": "lookup:0",
                "content": "first",
            },
        ],
        ChatParams(),
    )

    assert [message["content"] for message in conversation[1:]] == [
        "first",
        "second",
    ]
    assert conversation[1]["tool"] == "lookup"
    assert conversation[1]["index"] == 1
    assert conversation[2]["tool"] == "lookup"
    assert conversation[2]["index"] == 2
    assert tokenizer.conversations[-1] == conversation


def test_render_messages_ignores_client_supplied_xtml_tool_attrs():
    tokenizer = StubTokenizer([1, 2, 3])
    renderer = _make_renderer(tokenizer)

    conversation, _ = renderer.render_messages(
        [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "lookup:0",
                        "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"},
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "unknown",
                "tool": "lookup",
                "index": 1,
                "content": "result",
            },
        ],
        ChatParams(),
    )

    assert "tool" not in conversation[1]
    assert "index" not in conversation[1]


@pytest.mark.asyncio
async def test_render_messages_async_returns_token_prompt():
    renderer = _make_renderer(StubTokenizer([4, 5]))

    conversation, prompt = await renderer.render_messages_async(
        [{"role": "user", "content": "hi"}], ChatParams()
    )

    assert prompt == {"prompt_token_ids": [4, 5]}
    assert conversation[0]["role"] == "user"
