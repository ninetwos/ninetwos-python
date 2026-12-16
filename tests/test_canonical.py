from __future__ import annotations

import pytest

from ninetwos import RequestValidationError
from ninetwos._canonical import (
    canonical_json_bytes,
    canonicalize_chat_request,
    new_idempotency_key,
    validate_idempotency_key,
)


def make(**overrides):
    kwargs = {
        "model": "zuv-0.5",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_completion_tokens": 32,
        "stream": False,
    }
    kwargs.update(overrides)
    return canonicalize_chat_request(**kwargs)


def test_canonical_bytes_are_deterministic_and_key_order_independent():
    first = make(messages=[{"role": "user", "content": "Hello"}])
    second = make(messages=[{"content": "Hello", "role": "user"}])
    assert first.body == second.body
    assert first.sha256 == second.sha256
    assert first.body == canonical_json_bytes(first.payload)


def test_max_tokens_alias_normalizes_to_max_completion_tokens():
    aliased = make(max_completion_tokens=None, max_tokens=32)
    direct = make(max_completion_tokens=32)
    assert aliased.body == direct.body
    assert b"max_tokens" not in aliased.body


def test_canonical_payload_is_stable_after_input_mutation():
    messages = [{"role": "user", "content": "Hello"}]
    request = make(messages=messages)
    messages[0]["content"] = "mutated"
    assert b"Hello" in request.body
    assert b"mutated" not in request.body


def test_stream_flag_is_part_of_identity():
    non_stream = make(stream=False)
    stream = make(stream=True)
    assert non_stream.sha256 != stream.sha256


@pytest.mark.parametrize(
    "overrides",
    [
        {"messages": []},
        {"messages": [{"role": "tool", "content": "x"}]},
        {"messages": [{"role": "user", "content": 3}]},
        {"messages": [None]},
        {"messages": [["user", "not-an-object"]]},
        {"messages": [{"role": "user", "content": "ok"}, None]},
        {"max_completion_tokens": 0},
        {"max_completion_tokens": True},
        {"temperature": 3},
        {"top_p": -0.1},
        {"stop": "not-a-list"},
        {"stop": ["a", "b", "c", "d", "e"]},
        {"reasoning_effort": ""},
        {"reasoning_effort": "default"},
        {"reasoning_effort": "Invalid Effort"},
        {"reasoning_effort": "1future"},
        {"reasoning_effort": "a" * 65},
        {"stream_options": {"include_usage": "yes"}},
    ],
)
def test_invalid_requests_fail_before_transport(overrides):
    with pytest.raises(RequestValidationError):
        make(**overrides)


def test_idempotency_key_validation():
    assert validate_idempotency_key("k" * 200) == "k" * 200
    with pytest.raises(RequestValidationError):
        validate_idempotency_key("")
    with pytest.raises(RequestValidationError):
        validate_idempotency_key("k" * 201)
    assert len(new_idempotency_key()) == 36

def test_max_tokens_alias_precedence_and_nullish_fallback():
    assert make(max_completion_tokens=100, max_tokens=200).payload["max_completion_tokens"] == 100
    assert make(max_completion_tokens=None, max_tokens=100).payload["max_completion_tokens"] == 100
    with pytest.raises(RequestValidationError) as caught:
        make(max_completion_tokens=None, max_tokens=None)
    assert caught.value.code == "invalid_max_completion_tokens"
    with pytest.raises(RequestValidationError) as caught:
        make(max_completion_tokens=0, max_tokens=100)
    assert caught.value.code == "invalid_max_completion_tokens"
    with pytest.raises(RequestValidationError) as caught:
        make(max_completion_tokens="100", max_tokens=100)
    assert caught.value.code == "invalid_max_completion_tokens"


def test_unknown_top_level_fields_are_ignored_for_canonical_identity():
    baseline = make()
    with_extra = make(extra_body={"future_field": {"nested": True}, "max_tokens": 999})
    assert with_extra.body == baseline.body
    assert with_extra.sha256 == baseline.sha256


def test_stream_options_is_strict():
    with pytest.raises(RequestValidationError) as caught:
        make(stream_options={"include_usage": True, "unknown": 1})
    assert caught.value.code == "invalid_stream_options"
    with pytest.raises(RequestValidationError) as caught:
        make(stream_options={"include_usage": "yes"})
    assert caught.value.code == "invalid_stream_options"
    assert make(stream_options={}).payload["stream_options"] == {}


def test_stream_must_be_boolean():
    assert make(stream=True).payload["stream"] is True
    assert make(stream=False).payload["stream"] is False
    for invalid in (1, 0, "true", "false", None, [], {}):
        with pytest.raises(RequestValidationError) as caught:
            make(stream=invalid)
        assert caught.value.code == "invalid_stream"


@pytest.mark.parametrize(
    "key",
    ["", " ", "abc def", " abc", "abc\n", "a\tb", "k" * 201, "ké"],
)
def test_idempotency_key_rejects_whitespace_controls_and_non_ascii(key):
    with pytest.raises(RequestValidationError) as caught:
        validate_idempotency_key(key)
    assert caught.value.code == "idempotency_key_required"


def test_idempotency_key_accepts_printable_non_whitespace_ascii():
    assert validate_idempotency_key("!~abc-123_XYZ") == "!~abc-123_XYZ"


def test_non_object_extra_body_is_invalid_request():
    with pytest.raises(RequestValidationError) as caught:
        make(extra_body=["not", "an", "object"])
    assert caught.value.code == "invalid_request"


def test_context_profile_and_medium_reasoning_are_canonical():
    request = make(context_profile="extended", reasoning_effort="medium")
    assert request.payload["context_profile"] == "extended"
    assert request.payload["reasoning_effort"] == "medium"
    assert b'"context_profile":"extended"' in request.body
    assert b'"reasoning_effort":"medium"' in request.body


@pytest.mark.parametrize("profile", ["", "Invalid Profile", "a" * 51, "/etc/passwd"])
def test_invalid_context_profile_is_rejected(profile):
    with pytest.raises(RequestValidationError) as caught:
        make(context_profile=profile)
    assert caught.value.code == "invalid_context_profile"


@pytest.mark.parametrize(
    "effort",
    ["none", "minimal", "low", "medium", "high", "xhigh", "max", "future_mode"],
)
def test_model_defined_reasoning_identifiers_pass_unchanged(effort):
    request = make(model="zuv-100", reasoning_effort=effort)
    assert request.payload["model"] == "zuv-100"
    assert request.payload["reasoning_effort"] == effort


def test_omitted_reasoning_stays_omitted():
    request = make(model="future-model")
    assert "reasoning_effort" not in request.payload


def test_default_reasoning_literal_is_ui_only_and_rejected_on_wire():
    with pytest.raises(RequestValidationError) as caught:
        make(reasoning_effort="default")
    assert caught.value.code == "invalid_reasoning_effort"


@pytest.mark.parametrize("model", ["", "Invalid Model", "-future", "a" * 101])
def test_invalid_model_identifiers_are_rejected(model):
    with pytest.raises(RequestValidationError) as caught:
        make(model=model)
    assert caught.value.code == "invalid_model"


def test_canonical_tool_contract_and_response_format():
    from ninetwos._canonical import canonicalize_chat_request

    request = canonicalize_chat_request(
        model="test-model",
        messages=[
            {"role": "user", "content": "weather?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "weather", "arguments": '{"city":"Paris"}'},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
        ],
        max_completion_tokens=512,
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "weather",
                    "description": "Get weather",
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
                },
            }
        ],
        tool_choice={"type": "function", "function": {"name": "weather"}},
        parallel_tool_calls=False,
        response_format={"type": "json_schema", "json_schema": {"name": "answer", "schema": {"type": "object"}}},
    )
    assert request.payload["tools"][0]["function"]["parameters"]["properties"]["city"]["type"] == "string"
    assert request.payload["messages"][1]["tool_calls"][0]["function"]["arguments"] == '{"city":"Paris"}'
    assert request.payload["messages"][2]["tool_call_id"] == "call_1"
    assert request.payload["response_format"]["type"] == "json_schema"
    assert request.payload["parallel_tool_calls"] is False
