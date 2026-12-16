"""Stateful offline test double for the provisional NineTwo's API.

Models the gateway's financially relevant behavior: idempotency keys bind to
exact request bytes, completed replays return the stored response, in-progress
duplicates get 409, and a request executes at most once. Faults are injected
at the httpx transport boundary so the SDK's real retry/recovery/SSE code runs.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import parse_qs

import httpx


@dataclass
class Record:
    key: str
    payload: bytes
    request_id: str
    credential: str = ""
    state: str = "in_progress"
    response: dict[str, Any] | None = None
    replays_before_complete: int = 0
    created: int = field(default_factory=lambda: 1_700_000_000)


class SyncFaultStream(httpx.SyncByteStream):
    def __init__(self, chunks: list[bytes], fault_after: int | None = None) -> None:
        self._chunks = chunks
        self._fault_after = fault_after

    def __iter__(self):
        for index, chunk in enumerate(self._chunks):
            if self._fault_after is not None and index >= self._fault_after:
                raise httpx.ReadError("simulated mid-stream disconnect")
            yield chunk
        if self._fault_after is not None and len(self._chunks) >= self._fault_after:
            raise httpx.ReadError("simulated mid-stream disconnect")


class AsyncFaultStream(httpx.AsyncByteStream):
    def __init__(self, chunks: list[bytes], fault_after: int | None = None) -> None:
        self._chunks = chunks
        self._fault_after = fault_after

    async def __aiter__(self):
        for index, chunk in enumerate(self._chunks):
            if self._fault_after is not None and index >= self._fault_after:
                raise httpx.ReadError("simulated mid-stream disconnect")
            yield chunk
        if self._fault_after is not None and len(self._chunks) >= self._fault_after:
            raise httpx.ReadError("simulated mid-stream disconnect")


@dataclass
class _NewChat:
    record: Record
    drop: bool
    unknown: bool
    state_after_drop: str


@dataclass
class _PreDispatchError:
    status: int
    payload: dict[str, Any]
    headers: dict[str, str]


class MockServer:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.records: dict[str, Record] = {}
        self.executions = 0
        self.chat_posts = 0
        self.replays = 0
        self.replay_content_types: list[str] = []
        self.new_financial_rows = 0
        self.new_metering_rows = 0
        self.serving_outage = False
        self.attempts = 0
        self.idempotency_keys_seen: list[str] = []
        self.payloads_seen: list[bytes] = []
        self.operation_ids_seen: list[str] = []
        self.request_log: list[tuple[str, str]] = []
        self.last_query: dict[str, list[str]] = {}

        # Fault/behavior knobs.
        self.connect_failures = 0
        self.response_delay = 0.0
        self.async_response_delay = 0.0
        self.drop_after_dispatch = 0
        self.state_after_drop = "completed"
        self.replays_before_complete = 0
        self.unknown_after_dispatch = 0
        self.unknown_includes_request_id = True
        self.http_error_sequence: list[tuple[int, dict[str, Any], dict[str, str]]] = []
        self.response_text = "Hello"
        self.reasoning_content: str | None = None
        self.prompt_tokens = 3
        self.completion_tokens = 2
        self.stream_text_parts: list[str] | None = None
        self.stream_fault_after: int | None = None
        self.stream_omit_done = False
        self.stream_include_usage: bool | None = None
        self.status_overrides: dict[str, str] = {}
        self.models_payload: dict[str, Any] = {
            "object": "list",
            "data": [
                {
                    "id": "zuv-0.5",
                    "object": "model",
                    "owned_by": "NineTwo's",
                    "pricing": {
                        "currency": "USD",
                        "input_per_million_tokens": "1.25",
                        "output_per_million_tokens": "2.85",
                    },
                    "context_profiles": [
                        {
                            "id": "standard",
                            "display_name": "Standard (256K)",
                            "context_window": 262144,
                            "max_output_tokens": 16384,
                            "default": True,
                            "qualification": "qualified",
                        },
                        {
                            "id": "extended",
                            "display_name": "Extended (1M)",
                            "context_window": 1048576,
                            "max_output_tokens": 16384,
                            "default": False,
                            "qualification": "qualified",
                        },
                    ],
                    "reasoning_efforts": ["low", "medium", "high"],
                    "default_reasoning_effort": "medium",
                    "capabilities": {
                        "version": "1",
                        "limits": {
                            "context_window": {
                                "profile": 32768,
                                "serving": 98304,
                                "effective": 32768,
                            },
                            "max_output_tokens": {
                                "profile": 4096,
                                "serving": 8192,
                                "effective": 4096,
                                "recommended": 4096,
                            },
                        },
                        "features": {
                            "streaming": True,
                            "cancellation": True,
                            "execution_lookup": True,
                            "tool_calls": False,
                            "reasoning_effort": None,
                        },
                    },
                }
            ],
        }
        self.usage_payload: dict[str, Any] = {
            "object": "list",
            "summary": {
                "requests": 1,
                "input_tokens": 3,
                "output_tokens": 2,
                "measured": 1,
                "errors": 0,
                "completed": 1,
                "cancelled": 0,
                "infrastructure_failures": 0,
            },
            "data": [
                {
                    "id": "meter-1",
                    "execution_id": "exec-1",
                    "model": {"id": "zuv-0.5", "name": "zuv-0.5"},
                    "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5},
                    "finish_reason": "stop",
                    "outcome": "completed",
                    "price": {
                        "currency": "USD",
                        "input_per_million_tokens": "1.25",
                        "output_per_million_tokens": "2.85",
                    },
                    "evidence": {
                        "digest": "abc123",
                        "model_revision": "rev-1",
                        "tokenizer_revision": "tok-1",
                        "price_revision": "price-1",
                    },
                    "created_at": "2026-01-01T00:00:00Z",
                }
            ],
        }

    # ── entry points ────────────────────────────────────────────────────
    def sync_handler(self, request: httpx.Request) -> httpx.Response:
        self._begin_attempt(request)
        self._maybe_connect_failure(request)
        if request.url.path == "/v1/chat/completions":
            return self._sync_chat(request)
        return self._other(request)

    async def async_handler(self, request: httpx.Request) -> httpx.Response:
        self._begin_attempt(request)
        self._maybe_connect_failure(request)
        if request.url.path == "/v1/chat/completions":
            return await self._async_chat(request)
        return self._other(request)

    def _begin_attempt(self, request: httpx.Request) -> None:
        with self.lock:
            self.attempts += 1
            self.request_log.append((request.method, request.url.path))
            if request.url.query:
                self.last_query = parse_qs(request.url.query.decode())
            if request.url.path == "/v1/chat/completions":
                self.idempotency_keys_seen.append(request.headers.get("idempotency-key", ""))
                self.payloads_seen.append(request.content)
                self.operation_ids_seen.append(request.headers.get("x-client-operation-id", ""))

    def _maybe_connect_failure(self, request: httpx.Request) -> None:
        with self.lock:
            if self.connect_failures > 0:
                self.connect_failures -= 1
                raise httpx.ConnectError("simulated connect failure", request=request)

    def _other(self, request: httpx.Request) -> httpx.Response:
        with self.lock:
            if self.http_error_sequence:
                status, payload, headers = self.http_error_sequence.pop(0)
                return httpx.Response(status, json=payload, headers=headers)
        if request.url.path == "/v1/models":
            if self.serving_outage:
                return httpx.Response(
                    503,
                    json={
                        "error": {
                            "code": "model_unavailable",
                            "message": "Model is unavailable.",
                        }
                    },
                )
            return httpx.Response(200, json=self.models_payload)
        if request.url.path == "/api/v1/status":
            return httpx.Response(
                200,
                json={"service": "ninetwos-platform", "status": "ok"},
                headers={"Cache-Control": "private, no-store"},
            )
        if request.url.path == "/v1/usage":
            return httpx.Response(200, json=self.usage_payload)
        if request.url.path.startswith("/v1/requests/"):
            return self._request_state_response(request.url.path.rsplit("/", 1)[-1])
        return httpx.Response(404, json={"error": {"code": "not_found", "message": "Not found."}})

    def _request_state_response(self, request_id: str) -> httpx.Response:
        with self.lock:
            record = next((r for r in self.records.values() if r.request_id == request_id), None)
            if record is None:
                return httpx.Response(
                    404, json={"error": {"code": "not_found", "message": "Request not found."}}
                )
            raw_state = self.status_overrides.get(request_id, record.state)
            state = {"in_progress": "processing"}.get(raw_state, raw_state)
            usage = record.response.get("usage") if record.response else None
            return httpx.Response(
                200,
                json={
                    "id": record.request_id,
                    "status": state,
                    "status_detail": f"State is {state}.",
                    "input_tokens": usage.get("prompt_tokens") if usage else None,
                    "output_tokens": usage.get("completion_tokens") if usage else None,
                    "finish_reason": "stop" if state == "completed" else None,
                    "dispatched_at": "2026-01-01T00:00:00Z",
                    "first_token_at": "2026-01-01T00:00:01Z" if state == "completed" else None,
                    "completed_at": "2026-01-01T00:00:02Z" if state == "completed" else None,
                    "created_at": "2026-01-01T00:00:00Z",
                },
            )

    # ── chat state machine ──────────────────────────────────────────────
    def _chat_begin(self, request: httpx.Request) -> _NewChat | _PreDispatchError | httpx.Response:
        body = request.content
        key = request.headers.get("idempotency-key", "")
        credential = request.headers.get("authorization", "")
        with self.lock:
            self.chat_posts += 1
            if self.http_error_sequence:
                status, payload, headers = self.http_error_sequence.pop(0)
                return _PreDispatchError(status=status, payload=payload, headers=headers)
            record = self.records.get(key)
            if record is not None:
                if record.credential != credential:
                    return httpx.Response(
                        409,
                        json={
                            "error": {
                                "code": "idempotency_conflict",
                                "message": "This Idempotency-Key was already used with a different credential.",
                            }
                        },
                    )
                if record.payload != body:
                    return httpx.Response(
                        409,
                        json={
                            "error": {
                                "code": "idempotency_conflict",
                                "message": "Idempotency key reused with a different payload.",
                            }
                        },
                    )
                return self._replay_locked(record)
            if self.serving_outage:
                return _PreDispatchError(
                    status=503,
                    payload={
                        "error": {
                            "code": "model_unavailable",
                            "message": "Model is unavailable.",
                        }
                    },
                    headers={},
                )
            record = Record(
                key=key,
                payload=body,
                request_id=str(uuid.uuid4()),
                credential=credential,
                replays_before_complete=self.replays_before_complete,
            )
            self.records[key] = record
            self.executions += 1
            self.new_financial_rows += 1
            self.new_metering_rows += 1
            drop = self.drop_after_dispatch > 0
            if drop:
                self.drop_after_dispatch -= 1
            unknown = self.unknown_after_dispatch > 0
            if unknown:
                self.unknown_after_dispatch -= 1
            return _NewChat(
                record=record,
                drop=drop,
                unknown=unknown,
                state_after_drop=self.state_after_drop,
            )

    def _replay_locked(self, record: Record) -> httpx.Response:
        self.replays += 1
        if record.state in ("released", "rejected"):
            return httpx.Response(
                409,
                json={
                    "error": {
                        "code": "terminal_outcome",
                        "message": "This execution has reached a terminal outcome.",
                    }
                },
                headers={"X-Request-Id": record.request_id},
            )
        if record.state == "completed" and record.response is not None:
            response = httpx.Response(
                200, json=record.response, headers={"X-Request-Id": record.request_id}
            )
            self.replay_content_types.append(response.headers.get("content-type", ""))
            return response
        if record.state == "in_progress" and record.replays_before_complete > 0:
            record.replays_before_complete -= 1
            if record.replays_before_complete == 0:
                record.state = "completed"
        return httpx.Response(
            409,
            json={
                "error": {
                    "code": "execution_in_progress",
                    "message": "This idempotent request is already executing.",
                }
            },
            headers={"X-Request-Id": record.request_id},
        )

    def _sync_chat(self, request: httpx.Request) -> httpx.Response:
        begun = self._chat_begin(request)
        if isinstance(begun, httpx.Response):
            return begun
        if isinstance(begun, _PreDispatchError):
            return httpx.Response(begun.status, json=begun.payload, headers=begun.headers)
        if self.response_delay:
            time.sleep(self.response_delay)
        return self._complete_new_request(begun)

    async def _async_chat(self, request: httpx.Request) -> httpx.Response:
        begun = self._chat_begin(request)
        if isinstance(begun, httpx.Response):
            return begun
        if isinstance(begun, _PreDispatchError):
            return httpx.Response(begun.status, json=begun.payload, headers=begun.headers)
        if self.async_response_delay:
            await asyncio.sleep(self.async_response_delay)
        request_json = json.loads(begun.record.payload)
        if request_json.get("stream") is True and not begun.drop and not begun.unknown:
            completion = self._completion(begun.record, request_json)
            begun.record.response = completion
            return await self._async_stream_response(
                begun.record, request_json, {"X-Request-Id": begun.record.request_id}
            )
        return self._complete_new_request(begun)

    def _complete_new_request(self, begun: _NewChat) -> httpx.Response:
        record = begun.record
        request_json = json.loads(record.payload)
        is_stream = request_json.get("stream") is True
        completion = self._completion(record, request_json)
        record.response = completion
        headers = {"X-Request-Id": record.request_id}

        if begun.drop:
            record.state = begun.state_after_drop
            raise httpx.ReadTimeout("simulated lost response after dispatch")
        if begun.unknown:
            record.state = "completed"
            response_headers = dict(headers)
            if not self.unknown_includes_request_id:
                response_headers.pop("X-Request-Id", None)
            return httpx.Response(
                503,
                json={
                    "error": {
                        "code": "inference_outcome_unknown",
                        "message": "The inference outcome requires reconciliation.",
                    }
                },
                headers=response_headers,
            )
        if is_stream:
            return self._stream_response(record, request_json, headers)
        record.state = "completed"
        return httpx.Response(200, json=completion, headers=headers)

    def _completion(self, record: Record, request_json: dict[str, Any]) -> dict[str, Any]:
        prompt = self.prompt_tokens
        completion = self.completion_tokens
        return {
            "id": record.request_id,
            "object": "chat.completion",
            "created": record.created,
            "model": request_json.get("model", ""),
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": self.response_text,
                        **(
                            {"reasoning_content": self.reasoning_content}
                            if self.reasoning_content is not None
                            else {}
                        ),
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt,
                "completion_tokens": completion,
                "total_tokens": prompt + completion,
            },
        }

    def _stream_events(self, record: Record, request_json: dict[str, Any]) -> list[bytes]:
        parts = self.stream_text_parts or [self.response_text]
        include_usage = self.stream_include_usage
        if include_usage is None:
            include_usage = bool((request_json.get("stream_options") or {}).get("include_usage"))
        prompt = self.prompt_tokens
        completion = self.completion_tokens
        events: list[bytes] = []
        for index, part in enumerate(parts):
            delta: dict[str, Any] = {"role": "assistant", "content": part}
            if index == 0 and self.reasoning_content is not None:
                delta["reasoning_content"] = self.reasoning_content
            chunk = {
                "id": record.request_id,
                "object": "chat.completion.chunk",
                "created": record.created,
                "model": request_json.get("model", ""),
                "choices": [
                    {"index": 0, "delta": delta, "finish_reason": None}
                ],
            }
            events.append(f"data: {json.dumps(chunk)}\n\n".encode())
        final_chunk = {
            "id": record.request_id,
            "object": "chat.completion.chunk",
            "created": record.created,
            "model": request_json.get("model", ""),
            "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        }
        events.append(f"data: {json.dumps(final_chunk)}\n\n".encode())
        if include_usage:
            events.append(
                f"data: {json.dumps({'usage': {'prompt_tokens': prompt, 'completion_tokens': completion, 'total_tokens': prompt + completion}})}\n\n".encode()
            )
        if not self.stream_omit_done:
            events.append(b"data: [DONE]\n\n")
        return events

    def _stream_state(self, record: Record) -> int | None:
        fault = self.stream_fault_after
        record.state = "requires_review" if fault is not None else "completed"
        return fault

    def _stream_response(
        self, record: Record, request_json: dict[str, Any], headers: dict[str, str]
    ) -> httpx.Response:
        fault = self._stream_state(record)
        return httpx.Response(
            200,
            headers={**headers, "Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
            stream=SyncFaultStream(self._stream_events(record, request_json), fault),
        )

    async def _async_stream_response(
        self, record: Record, request_json: dict[str, Any], headers: dict[str, str]
    ) -> httpx.Response:
        fault = self._stream_state(record)
        return httpx.Response(
            200,
            headers={**headers, "Content-Type": "text/event-stream", "Cache-Control": "no-cache"},
            stream=AsyncFaultStream(self._stream_events(record, request_json), fault),
        )
