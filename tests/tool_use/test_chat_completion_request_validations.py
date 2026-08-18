# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
from vllm.exceptions import VLLMValidationError


def test_chat_completion_request_with_no_tools():
    # tools key is not present
    request = ChatCompletionRequest.model_validate(
        {
            "messages": [{"role": "user", "content": "Hello"}],
            "model": "facebook/opt-125m",
        }
    )
    assert request.tool_choice == "none"

    # tools key is None
    request = ChatCompletionRequest.model_validate(
        {
            "messages": [{"role": "user", "content": "Hello"}],
            "model": "facebook/opt-125m",
            "tools": None,
        }
    )
    assert request.tool_choice == "none"

    # tools key present but empty -- should be rejected
    with pytest.raises(VLLMValidationError, match="must not be an empty array"):
        ChatCompletionRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "Hello"}],
                "model": "facebook/opt-125m",
                "tools": [],
            }
        )


@pytest.mark.parametrize("tool_choice", ["auto", "required"])
def test_chat_completion_request_with_tool_choice_but_no_tools(tool_choice):
    with pytest.raises(
        VLLMValidationError, match="When using `tool_choice`, tools must be declared"
    ):
        ChatCompletionRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "Hello"}],
                "model": "facebook/opt-125m",
                "tool_choice": tool_choice,
            }
        )

    with pytest.raises(
        VLLMValidationError, match="When using `tool_choice`, tools must be declared"
    ):
        ChatCompletionRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "Hello"}],
                "model": "facebook/opt-125m",
                "tool_choice": tool_choice,
                "tools": None,
            }
        )


def test_reasoning_content_normalized_to_reasoning():
    request = ChatCompletionRequest.model_validate(
        {
            "messages": [
                {"role": "user", "content": "What is 2+2?"},
                {
                    "role": "assistant",
                    "content": "4",
                    "reasoning_content": "2+2 equals 4",
                },
                {"role": "user", "content": "Are you sure?"},
            ],
            "model": "facebook/opt-125m",
        }
    )
    assistant_msg = request.messages[1]
    assert assistant_msg.get("reasoning") == "2+2 equals 4"
    assert "reasoning_content" not in assistant_msg


def test_reasoning_takes_precedence_over_reasoning_content():
    request = ChatCompletionRequest.model_validate(
        {
            "messages": [
                {"role": "user", "content": "What is 2+2?"},
                {
                    "role": "assistant",
                    "content": "4",
                    "reasoning": "from reasoning field",
                    "reasoning_content": "from reasoning_content field",
                },
            ],
            "model": "facebook/opt-125m",
        }
    )
    assistant_msg = request.messages[1]
    assert assistant_msg.get("reasoning") == "from reasoning field"
    assert "reasoning_content" not in assistant_msg


def test_no_reasoning_fields_unchanged():
    request = ChatCompletionRequest.model_validate(
        {
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi"},
            ],
            "model": "facebook/opt-125m",
        }
    )
    assistant_msg = request.messages[1]
    assert assistant_msg.get("reasoning") is None
    assert "reasoning_content" not in assistant_msg


@pytest.mark.parametrize(
    "partial_message",
    [
        {"content": "The answer begins", "partial": True},
        {"content": "", "name": "Kal'tsit", "partial": True},
        {
            "content": "The answer begins",
            "reasoning_content": "First inspect the constraints.",
            "partial": True,
        },
    ],
)
def test_partial_assistant_message_enables_continuation(partial_message):
    request = ChatCompletionRequest.model_validate(
        {
            "messages": [
                {"role": "user", "content": "Continue"},
                {"role": "assistant", **partial_message},
            ],
            "model": "kimi-k3",
        }
    )

    assert request.add_generation_prompt is False
    assert request.continue_final_message is True
    assert request.messages[-1]["partial"] is True


@pytest.mark.parametrize(
    "messages",
    [
        [
            {"role": "assistant", "content": "prefix", "partial": True},
            {"role": "user", "content": "later message"},
        ],
        [{"role": "user", "content": "prefix", "partial": True}],
    ],
)
def test_partial_message_must_be_final_assistant(messages):
    with pytest.raises(VLLMValidationError, match="partial=true"):
        ChatCompletionRequest.model_validate(
            {
                "messages": messages,
                "model": "kimi-k3",
            }
        )


@pytest.mark.parametrize("partial", [1, "true"])
def test_partial_message_requires_json_boolean(partial):
    with pytest.raises(VLLMValidationError, match="JSON boolean"):
        ChatCompletionRequest.model_validate(
            {
                "messages": [
                    {"role": "user", "content": "Continue"},
                    {
                        "role": "assistant",
                        "content": "prefix",
                        "partial": partial,
                    },
                ],
                "model": "kimi-k3",
            }
        )


SAMPLE_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the weather",
        "parameters": {
            "type": "object",
            "properties": {"location": {"type": "string"}},
        },
    },
}


@pytest.mark.parametrize("role", ["system", "developer"])
def test_message_level_tools_enable_auto_tool_choice(role):
    request = ChatCompletionRequest.model_validate(
        {
            "messages": [
                {
                    "role": role,
                    "content": "Use the declared tool.",
                    "tools": [SAMPLE_TOOL],
                },
                {"role": "user", "content": "What is the weather?"},
            ],
            "model": "kimi-k3",
        }
    )

    assert request.tool_choice == "auto"
    assert request.tools is None
    assert request.build_chat_params(None, "string").tool_choice == "auto"


def test_named_tool_choice_accepts_message_level_declaration():
    request = ChatCompletionRequest.model_validate(
        {
            "messages": [
                {"role": "system", "content": "Use tools.", "tools": [SAMPLE_TOOL]},
                {"role": "user", "content": "What is the weather?"},
            ],
            "model": "kimi-k3",
            "tool_choice": {
                "type": "function",
                "function": {"name": "get_weather"},
            },
        }
    )

    assert request.tool_choice.function.name == "get_weather"


def test_named_tool_choice_rejects_unknown_message_level_tool():
    with pytest.raises(VLLMValidationError, match="does not match any"):
        ChatCompletionRequest.model_validate(
            {
                "messages": [
                    {
                        "role": "system",
                        "content": "Use tools.",
                        "tools": [SAMPLE_TOOL],
                    },
                    {"role": "user", "content": "What is the weather?"},
                ],
                "model": "kimi-k3",
                "tool_choice": {
                    "type": "function",
                    "function": {"name": "unknown"},
                },
            }
        )


def test_structured_outputs_with_named_tool_choice_rejected():
    """structured_outputs cannot be combined with a named tool_choice."""
    with pytest.raises(
        VLLMValidationError,
        match="structured outputs or tools, not both",
    ):
        ChatCompletionRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "Hello"}],
                "model": "facebook/opt-125m",
                "tools": [SAMPLE_TOOL],
                "tool_choice": {
                    "type": "function",
                    "function": {"name": "get_weather"},
                },
                "structured_outputs": {"json": {"type": "object"}},
            }
        )


def test_structured_outputs_with_auto_tool_choice_allowed():
    """structured_outputs with tool_choice 'auto' should be allowed."""
    request = ChatCompletionRequest.model_validate(
        {
            "messages": [{"role": "user", "content": "Hello"}],
            "model": "facebook/opt-125m",
            "tools": [SAMPLE_TOOL],
            "tool_choice": "auto",
            "structured_outputs": {"json": {"type": "object"}},
        }
    )
    assert request.tool_choice == "auto"


def test_multiple_structured_outputs_rejected():
    """Only one kind of structured output constraint is allowed."""
    with pytest.raises(
        VLLMValidationError,
        match="You can only use one kind of constraints",
    ):
        ChatCompletionRequest.model_validate(
            {
                "messages": [{"role": "user", "content": "Hello"}],
                "model": "facebook/opt-125m",
                "structured_outputs": {
                    "json": {"type": "object"},
                    "regex": ".*",
                },
            }
        )
