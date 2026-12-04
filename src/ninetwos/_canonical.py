"""Canonical request construction.

One logical SDK operation owns exactly one idempotency key and one canonical
byte sequence. Every retry, recovery replay and manual idempotent replay uses
those same bytes; the SDK never re-serializes a mutated payload mid-flight.

The gateway currently derives its own canonical form from the validated
request (fixed field order). Our canonical form is a deterministic,
language-neutral JSON encoding of the supported subset; because the gateway
parses and re-validates the body, key order does not affect its idempotency
digest. What matters for safe retries is that the bytes are stable.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ._errors import RequestValidationError

MAX_MESSAGES = 100
MAX_CONTENT_LENGTH = 32_768
MAX_STOP_SEQUENCES = 4
MAX_IDEMPOTENCY_KEY_LENGTH = 200


@dataclass(frozen=True)
class CanonicalRequest:
    payload: Mapping[str, Any]
    body: bytes
    sha256: str

    def header_value(self) -> str:
        return self.sha256


def new_idempotency_key() -> str:
    """Generate a fresh key for a new logical operation."""

    return str(uuid.uuid4())


def validate_idempotency_key(key: str) -> str:
    if not isinstance(key, str) or not key or len(key) > MAX_IDEMPOTENCY_KEY_LENGTH:
        raise RequestValidationError(
            f"idempotency_key must be a string of 1–{MAX_IDEMPOTENCY_KEY_LENGTH} characters."
        )
    return key


def canonical_json_bytes(payload: Mapping[str, Any]) -> bytes:
    """Deterministic JSON: sorted keys, compact UTF-8, no NaN/Infinity."""

    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")


def payload_sha256(body: bytes) -> str:
    return hashlib.sha256(body).hexdigest()


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise RequestValidationError(f"{label} must be an object.")
    return value


def _normalize_messages(messages: Any) -> list[dict[str, str]]:
    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence):
        raise RequestValidationError("messages must be a sequence of message objects.")
    if not 1 <= len(messages) <= MAX_MESSAGES:
        raise RequestValidationError(f"messages must contain between 1 and {MAX_MESSAGES} entries.")
    normalized: list[dict[str, str]] = []
    for index, item in enumerate(messages):
        message = _require_mapping(item, f"messages[{index}]")
        role = message.get("role")
        content = message.get("content")
        if role not in ("system", "user", "assistant"):
            raise RequestValidationError(
                f"messages[{index}].role must be one of: system, user, assistant."
            )
        if not isinstance(content, str) or len(content) > MAX_CONTENT_LENGTH:
            raise RequestValidationError(
                f"messages[{index}].content must be a string of at most {MAX_CONTENT_LENGTH} characters."
            )
        # Unknown OpenAI message fields (name, tool_calls, ...) are outside the
        # provisional contract. They are intentionally not sent or hashed.
        normalized.append({"role": role, "content": content})
    return normalized


def _normalize_stop(stop: Any) -> list[str]:
    if isinstance(stop, (str, bytes)) or not isinstance(stop, Sequence):
        raise RequestValidationError("stop must be a sequence of at most 4 strings.")
    if len(stop) > MAX_STOP_SEQUENCES or not all(isinstance(item, str) for item in stop):
        raise RequestValidationError("stop must be a sequence of at most 4 strings.")
    return list(stop)


def canonicalize_chat_request(
    *,
    model: Any,
    messages: Any,
    max_completion_tokens: Any,
    max_tokens: Any = None,
    temperature: Any = None,
    top_p: Any = None,
    stop: Any = None,
    reasoning_effort: Any = None,
    stream: Any = False,
    stream_options: Any = None,
) -> CanonicalRequest:
    """Validate the supported subset and produce stable request bytes."""

    if not isinstance(model, str) or not model:
        raise RequestValidationError("model must be a non-empty string.")
    if max_tokens is not None:
        if max_completion_tokens is not None:
            raise RequestValidationError("Pass only one of max_completion_tokens or max_tokens.")
        max_completion_tokens = max_tokens
    if (
        not isinstance(max_completion_tokens, int)
        or isinstance(max_completion_tokens, bool)
        or max_completion_tokens < 1
    ):
        raise RequestValidationError("max_completion_tokens must be a positive integer.")
    if not isinstance(stream, bool):
        raise RequestValidationError("stream must be a boolean.")

    payload: dict[str, Any] = {
        "model": model,
        "messages": _normalize_messages(messages),
        "max_completion_tokens": max_completion_tokens,
        "stream": stream,
    }

    if temperature is not None:
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise RequestValidationError("temperature must be a number between 0 and 2.")
        if not 0 <= float(temperature) <= 2:
            raise RequestValidationError("temperature must be a number between 0 and 2.")
        payload["temperature"] = temperature
    if top_p is not None:
        if isinstance(top_p, bool) or not isinstance(top_p, (int, float)):
            raise RequestValidationError("top_p must be a number between 0 and 1.")
        if not 0 <= float(top_p) <= 1:
            raise RequestValidationError("top_p must be a number between 0 and 1.")
        payload["top_p"] = top_p
    if stop is not None:
        payload["stop"] = _normalize_stop(stop)
    if reasoning_effort is not None:
        if reasoning_effort not in ("low", "xhigh"):
            raise RequestValidationError("reasoning_effort must be 'low' or 'xhigh'.")
        payload["reasoning_effort"] = reasoning_effort
    if stream_options is not None:
        options = _require_mapping(stream_options, "stream_options")
        normalized_options: dict[str, Any] = {}
        if "include_usage" in options:
            include_usage = options["include_usage"]
            if not isinstance(include_usage, bool):
                raise RequestValidationError("stream_options.include_usage must be a boolean.")
            normalized_options["include_usage"] = include_usage
        payload["stream_options"] = normalized_options

    body = canonical_json_bytes(payload)
    return CanonicalRequest(payload=payload, body=body, sha256=payload_sha256(body))