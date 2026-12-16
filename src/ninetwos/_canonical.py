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
import re
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ._errors import RequestValidationError
from ._validation import is_valid_model_id, is_valid_reasoning_effort

MAX_MESSAGES = 100
MAX_CONTENT_LENGTH = 32_768
MAX_STOP_SEQUENCES = 4
MAX_IDEMPOTENCY_KEY_LENGTH = 200
# Idempotency keys: 1–200 printable, non-whitespace ASCII characters; no controls.
_IDEMPOTENCY_KEY_PATTERN = re.compile(r"^[\x21-\x7e]{1,200}$")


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
    if not isinstance(key, str) or not _IDEMPOTENCY_KEY_PATTERN.fullmatch(key):
        raise RequestValidationError(
            "idempotency_key must be 1–200 printable, non-whitespace ASCII "
            "characters (no spaces or control characters).",
            code="idempotency_key_required",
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
        raise RequestValidationError(
            "messages must be a sequence of message objects.", code="invalid_messages"
        )
    if not 1 <= len(messages) <= MAX_MESSAGES:
        raise RequestValidationError(
            f"messages must contain between 1 and {MAX_MESSAGES} entries.",
            code="invalid_messages",
        )
    normalized: list[dict[str, str]] = []
    for index, item in enumerate(messages):
        if not isinstance(item, Mapping):
            raise RequestValidationError(
                f"messages[{index}] must be an object.", code="invalid_messages"
            )
        message = item
        role = message.get("role")
        content = message.get("content")
        if role not in ("system", "user", "assistant"):
            raise RequestValidationError(
                f"messages[{index}].role must be one of: system, user, assistant.",
                code="invalid_message_role",
            )
        if not isinstance(content, str) or len(content) > MAX_CONTENT_LENGTH:
            raise RequestValidationError(
                f"messages[{index}].content must be a string of at most {MAX_CONTENT_LENGTH} characters.",
                code="invalid_message_content",
            )
        # Unknown message fields are ignored by the gateway's validated
        # canonical form, so they are not sent or hashed.
        normalized.append({"role": role, "content": content})
    return normalized


def _normalize_stop(stop: Any) -> list[str]:
    if isinstance(stop, (str, bytes)) or not isinstance(stop, Sequence):
        raise RequestValidationError(
            "stop must be a sequence of at most 4 strings.", code="invalid_stop"
        )
    if len(stop) > MAX_STOP_SEQUENCES or not all(isinstance(item, str) for item in stop):
        raise RequestValidationError(
            "stop must be a sequence of at most 4 strings.", code="invalid_stop"
        )
    return list(stop)


def canonicalize_chat_request(
    *,
    model: Any,
    messages: Any,
    max_completion_tokens: Any = None,
    max_tokens: Any = None,
    temperature: Any = None,
    top_p: Any = None,
    stop: Any = None,
    reasoning_effort: Any = None,
    context_profile: Any = None,
    stream: Any = False,
    stream_options: Any = None,
    extra_body: Any = None,
) -> CanonicalRequest:
    """Validate the qualified request subset and produce stable bytes.

    ``max_completion_tokens`` is canonical. ``max_tokens`` is a nullish-fallback
    alias: a present non-null canonical value wins and is never replaced by the
    alias. Unknown top-level fields (``extra_body``) are accepted but ignored
    for validation and idempotency, matching the gateway.
    """

    if not is_valid_model_id(model):
        raise RequestValidationError(
            "model must be a registered model identifier.", code="invalid_model"
        )

    if context_profile is not None and (
        not isinstance(context_profile, str)
        or not re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,49}", context_profile)
    ):
        raise RequestValidationError(
            "context_profile must be a valid profile identifier.",
            code="invalid_context_profile",
        )

    if max_completion_tokens is not None:
        resolved_max_tokens = max_completion_tokens
    elif max_tokens is not None:
        resolved_max_tokens = max_tokens
    else:
        raise RequestValidationError(
            "max_completion_tokens (or max_tokens) is required.",
            code="invalid_max_completion_tokens",
        )
    if (
        not isinstance(resolved_max_tokens, int)
        or isinstance(resolved_max_tokens, bool)
        or resolved_max_tokens < 1
    ):
        raise RequestValidationError(
            "max_completion_tokens must be a positive integer.",
            code="invalid_max_completion_tokens",
        )
    if not isinstance(stream, bool):
        raise RequestValidationError(
            "stream must be a boolean when present.", code="invalid_stream"
        )
    if extra_body is not None and not isinstance(extra_body, Mapping):
        raise RequestValidationError("extra_body must be an object.", code="invalid_request")

    payload: dict[str, Any] = {
        "model": model,
        "messages": _normalize_messages(messages),
        "max_completion_tokens": resolved_max_tokens,
        "stream": stream,
    }

    if context_profile is not None:
        payload["context_profile"] = context_profile

    if temperature is not None:
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise RequestValidationError(
                "temperature must be a number between 0 and 2.", code="invalid_temperature"
            )
        if not 0 <= float(temperature) <= 2:
            raise RequestValidationError(
                "temperature must be a number between 0 and 2.", code="invalid_temperature"
            )
        payload["temperature"] = temperature
    if top_p is not None:
        if isinstance(top_p, bool) or not isinstance(top_p, (int, float)):
            raise RequestValidationError(
                "top_p must be a number between 0 and 1.", code="invalid_top_p"
            )
        if not 0 <= float(top_p) <= 1:
            raise RequestValidationError(
                "top_p must be a number between 0 and 1.", code="invalid_top_p"
            )
        payload["top_p"] = top_p
    if stop is not None:
        payload["stop"] = _normalize_stop(stop)
    if reasoning_effort is not None:
        if not is_valid_reasoning_effort(reasoning_effort):
            raise RequestValidationError(
                'reasoning_effort must be a valid model-defined reasoning '
                'identifier; "default" is a UI-only selection.',
                code="invalid_reasoning_effort",
            )
        payload["reasoning_effort"] = reasoning_effort
    if stream_options is not None:
        if not isinstance(stream_options, Mapping):
            raise RequestValidationError(
                "stream_options must be an object.", code="invalid_stream_options"
            )
        options = stream_options
        unknown = set(options) - {"include_usage"}
        if unknown:
            raise RequestValidationError(
                "stream_options accepts only the boolean include_usage property.",
                code="invalid_stream_options",
            )
        normalized_options: dict[str, Any] = {}
        if "include_usage" in options:
            include_usage = options["include_usage"]
            if not isinstance(include_usage, bool):
                raise RequestValidationError(
                    "stream_options.include_usage must be a boolean.",
                    code="invalid_stream_options",
                )
            normalized_options["include_usage"] = include_usage
        payload["stream_options"] = normalized_options

    body = canonical_json_bytes(payload)
    return CanonicalRequest(payload=payload, body=body, sha256=payload_sha256(body))