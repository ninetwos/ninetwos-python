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


def _normalize_content(content: Any, index: int) -> Any:
    if isinstance(content, str):
        if len(content) > MAX_CONTENT_LENGTH:
            raise RequestValidationError(
                f"messages[{index}].content must be at most {MAX_CONTENT_LENGTH} characters.",
                code="invalid_message_content",
            )
        return content
    if content is None:
        return None
    if isinstance(content, (bytes, str)) or not isinstance(content, Sequence):
        raise RequestValidationError(
            f"messages[{index}].content must be a string, content parts, or null.",
            code="invalid_message_content",
        )
    text_length = 0
    for part in content:
        if not isinstance(part, Mapping):
            raise RequestValidationError(
                f"messages[{index}] has an invalid content part.",
                code="invalid_message_content",
            )
        if part.get("type") == "text" and isinstance(part.get("text"), str):
            text_length += len(part["text"])
        elif part.get("type") == "image_url":
            image = part.get("image_url")
            if not isinstance(image, Mapping) or not isinstance(image.get("url"), str):
                raise RequestValidationError(
                    f"messages[{index}] has invalid image content.",
                    code="invalid_message_content",
                )
            if len(image["url"]) > MAX_CONTENT_LENGTH:
                raise RequestValidationError(
                    f"messages[{index}] has invalid image content.",
                    code="invalid_message_content",
                )
        else:
            raise RequestValidationError(
                f"messages[{index}] has an unsupported content part.",
                code="invalid_message_content",
            )
    if text_length > MAX_CONTENT_LENGTH:
        raise RequestValidationError(
            f"messages[{index}].content must be at most {MAX_CONTENT_LENGTH} characters.",
            code="invalid_message_content",
        )
    return list(content)


def _normalize_tool_calls(value: Any, index: int) -> list[dict[str, Any]]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) > 64:
        raise RequestValidationError(
            f"messages[{index}].tool_calls must be a bounded array.",
            code="invalid_tool_calls",
        )
    normalized: list[dict[str, Any]] = []
    for tool_index, call in enumerate(value):
        if not isinstance(call, Mapping):
            raise RequestValidationError(
                f"messages[{index}] tool call {tool_index} is invalid.",
                code="invalid_tool_calls",
            )
        fn = call.get("function")
        if (
            not isinstance(call.get("id"), str)
            or call.get("type") != "function"
            or not isinstance(fn, Mapping)
            or not isinstance(fn.get("name"), str)
            or not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_-]{0,63}", fn["name"])
            or not isinstance(fn.get("arguments"), str)
        ):
            raise RequestValidationError(
                f"messages[{index}] tool call {tool_index} is invalid.",
                code="invalid_tool_calls",
            )
        normalized.append({
            "id": call["id"],
            "type": "function",
            "function": {"name": fn["name"], "arguments": fn["arguments"]},
        })
    return normalized


def _normalize_messages(messages: Any) -> list[dict[str, Any]]:
    if isinstance(messages, (str, bytes)) or not isinstance(messages, Sequence):
        raise RequestValidationError(
            "messages must be a sequence of message objects.", code="invalid_messages"
        )
    if not 1 <= len(messages) <= MAX_MESSAGES:
        raise RequestValidationError(
            f"messages must contain between 1 and {MAX_MESSAGES} entries.",
            code="invalid_messages",
        )
    normalized: list[dict[str, Any]] = []
    for index, item in enumerate(messages):
        if not isinstance(item, Mapping):
            raise RequestValidationError(
                f"messages[{index}] must be an object.", code="invalid_messages"
            )
        role = item.get("role")
        if role not in ("system", "user", "assistant", "tool"):
            raise RequestValidationError(
                f"messages[{index}].role must be one of: system, user, assistant, tool.",
                code="invalid_message_role",
            )
        result: dict[str, Any] = {
            "role": role,
            "content": _normalize_content(item.get("content"), index),
        }
        if "tool_calls" in item:
            result["tool_calls"] = _normalize_tool_calls(item.get("tool_calls"), index)
        if "tool_call_id" in item:
            tool_call_id = item.get("tool_call_id")
            if not isinstance(tool_call_id, str) or not tool_call_id:
                raise RequestValidationError(
                    f"messages[{index}].tool_call_id is invalid.",
                    code="invalid_tool_calls",
                )
            result["tool_call_id"] = tool_call_id
        if role == "tool" and "tool_call_id" not in result:
            raise RequestValidationError(
                f"messages[{index}] tool messages require tool_call_id.",
                code="invalid_tool_calls",
            )
        if "name" in item:
            name = item.get("name")
            if not isinstance(name, str) or not name:
                raise RequestValidationError(
                    f"messages[{index}].name is invalid.", code="invalid_messages"
                )
            result["name"] = name
        normalized.append(result)
    return normalized


def _normalize_tools(value: Any) -> list[dict[str, Any]] | None:
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) > 64:
        raise RequestValidationError(
            "tools must be a bounded array of function tools.", code="invalid_tools"
        )
    tools: list[dict[str, Any]] = []
    for index, tool in enumerate(value):
        if not isinstance(tool, Mapping):
            raise RequestValidationError(f"Tool {index} is invalid.", code="invalid_tools")
        fn = tool.get("function")
        if (
            tool.get("type") != "function"
            or not isinstance(fn, Mapping)
            or not isinstance(fn.get("name"), str)
            or not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_-]{0,63}", fn["name"])
            or (
                "parameters" in fn
                and not isinstance(fn.get("parameters"), Mapping)
            )
        ):
            raise RequestValidationError(f"Tool {index} is invalid.", code="invalid_tools")
        normalized: dict[str, Any] = {"type": "function", "function": {"name": fn["name"]}}
        if isinstance(fn.get("description"), str):
            normalized["function"]["description"] = fn["description"]
        if "parameters" in fn:
            normalized["function"]["parameters"] = dict(fn["parameters"])
        if isinstance(fn.get("strict"), bool):
            normalized["function"]["strict"] = fn["strict"]
        tools.append(normalized)
    return tools


def _normalize_tool_choice(value: Any) -> Any:
    if value is None:
        return None
    if value in ("none", "auto", "required"):
        return value
    if not isinstance(value, Mapping):
        raise RequestValidationError("tool_choice is invalid.", code="invalid_tool_choice")
    fn = value.get("function")
    if value.get("type") != "function" or not isinstance(fn, Mapping) or not isinstance(fn.get("name"), str):
        raise RequestValidationError("tool_choice is invalid.", code="invalid_tool_choice")
    return {"type": "function", "function": {"name": fn["name"]}}


def _normalize_response_format(value: Any) -> dict[str, Any] | None:
    if value is None:
        return None
    if not isinstance(value, Mapping):
        raise RequestValidationError(
            "response_format must be an object.", code="invalid_response_format"
        )
    if value.get("type") in ("text", "json_object"):
        return {"type": value["type"]}
    if value.get("type") == "json_schema" and isinstance(value.get("json_schema"), Mapping):
        return {"type": "json_schema", "json_schema": dict(value["json_schema"])}
    raise RequestValidationError("response_format is invalid.", code="invalid_response_format")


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
    tools: Any = None,
    tool_choice: Any = None,
    parallel_tool_calls: Any = None,
    response_format: Any = None,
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

    normalized_tools = _normalize_tools(tools)
    if normalized_tools is not None:
        payload["tools"] = normalized_tools
    normalized_tool_choice = _normalize_tool_choice(tool_choice)
    if normalized_tool_choice is not None:
        payload["tool_choice"] = normalized_tool_choice
    if parallel_tool_calls is not None:
        if not isinstance(parallel_tool_calls, bool):
            raise RequestValidationError(
                "parallel_tool_calls must be a boolean.", code="invalid_tool_choice"
            )
        payload["parallel_tool_calls"] = parallel_tool_calls
    normalized_response_format = _normalize_response_format(response_format)
    if normalized_response_format is not None:
        payload["response_format"] = normalized_response_format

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
