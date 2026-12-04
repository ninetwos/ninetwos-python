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
        {"max_completion_tokens": 0},
        {"max_completion_tokens": True},
        {"temperature": 3},
        {"top_p": -0.1},
        {"stop": "not-a-list"},
        {"stop": ["a", "b", "c", "d", "e"]},
        {"reasoning_effort": "medium"},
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