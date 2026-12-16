"""HTTP transport, retry/recovery state machine, and idempotency registry.

This module is intentionally isolated from resource interfaces. It owns the
financially sensitive invariants:

* one logical operation -> one idempotency key + one canonical byte sequence;
* retries never create a new key or re-serialize the payload;
* only failures known to be pre-dispatch are blindly retried;
* ambiguous post-dispatch failures use idempotent replay + authoritative
  request-status lookup, and terminate in ``OutcomeUnknownError`` when no
  authoritative answer is available;
* streams are never restarted after dispatch.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote

import httpx

from ._canonical import CanonicalRequest, new_idempotency_key, validate_idempotency_key
from ._errors import (
    APIConnectionError,
    APIError,
    APIResponseError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    IdempotencyConflictError,
    InferenceUnavailableError,
    OutcomeUnknownError,
    RequestInProgressError,
    RequestValidationError,
    ServiceUnavailableError,
    TerminalOutcomeError,
    UnexpectedResponseError,
    build_api_error,
    parse_error_body,
)
from ._retry import (
    RetryDecision,
    RetryPolicy,
    classify_exception,
    classify_status,
    parse_retry_after,
    sleep_for_retry,
)
from ._streaming import AsyncStream, Stream
from ._types import ChatCompletion, ModelList, RequestState, ResponseMeta, ServiceStatus, UsageList
from ._validation import is_valid_model_id
from ._version import __version__

DEFAULT_BASE_URL = "https://api.ninetwos.com"
DEFAULT_TIMEOUT = httpx.Timeout(connect=5.0, read=600.0, write=30.0, pool=5.0)
DEFAULT_USER_AGENT = f"ninetwos-python/{__version__}"


def resolve_timeout(value: float | httpx.Timeout | None) -> httpx.Timeout:
    if value is None:
        return DEFAULT_TIMEOUT
    if isinstance(value, httpx.Timeout):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        return httpx.Timeout(float(value))
    raise RequestValidationError("timeout must be a positive number, httpx.Timeout, or None.")


def _model_list_from_response(data: Mapping[str, Any], meta: ResponseMeta) -> ModelList:
    """Validate discovery before exposing it.

    A successful HTTP response with an unexpected shape is an explicit
    ``UnexpectedResponseError``; the SDK never turns it into an empty list,
    a bootstrap model, or fabricated capability metadata.
    """

    def malformed(message: str) -> UnexpectedResponseError:
        return UnexpectedResponseError(
            f"Malformed model discovery response: {message}",
            status_code=200,
            request_id=meta.request_id,
            body=dict(data),
        )

    if data.get("object") != "list" or not isinstance(data.get("data"), list):
        raise malformed('expected object="list" and a data array.')
    for entry in data["data"]:
        if not isinstance(entry, Mapping):
            raise malformed("each model must be an object.")
        if not is_valid_model_id(entry.get("id")):
            raise malformed("model.id must be a valid registered model identifier.")
        if entry.get("object") != "model":
            raise malformed('model.object must be "model".')
        if not isinstance(entry.get("owned_by"), str):
            raise malformed("model.owned_by must be a string.")
        capabilities = entry.get("capabilities")
        if not isinstance(capabilities, Mapping):
            raise malformed("model.capabilities must be an object.")
        if capabilities.get("version") != "1":
            raise malformed('capabilities.version must be "1".')
        if not isinstance(capabilities.get("limits"), Mapping):
            raise malformed("capabilities.limits must be an object.")
        if not isinstance(capabilities.get("features"), Mapping):
            raise malformed("capabilities.features must be an object.")
        for owner, field in (
            (entry, "reasoning_efforts"),
            (capabilities, "reasoning_efforts"),
        ):
            efforts = owner.get(field)
            if efforts is not None and (
                not isinstance(efforts, list)
                or not all(isinstance(effort, str) for effort in efforts)
            ):
                raise malformed(f"{field} must be an array of strings.")
        for owner, field in (
            (entry, "default_reasoning_effort"),
            (capabilities, "default_reasoning_effort"),
        ):
            default_effort = owner.get(field)
            if default_effort is not None and not isinstance(default_effort, str):
                raise malformed(f"{field} must be a string or null.")
    try:
        return ModelList.from_dict(data, meta)
    except ValueError as exc:
        raise malformed(str(exc)) from exc


@dataclass(frozen=True)
class TransportConfig:
    api_key: str | None
    base_url: str = DEFAULT_BASE_URL
    timeout: float | httpx.Timeout | None = None
    retry_policy: RetryPolicy = field(default_factory=RetryPolicy)
    recovery_enabled: bool = True
    recovery_timeout: float = 30.0
    recovery_max_attempts: int = 4
    recovery_poll_interval: float = 1.0
    default_headers: Mapping[str, str] = field(default_factory=dict)
    user_agent: str = DEFAULT_USER_AGENT

    def __post_init__(self) -> None:
        if not isinstance(self.base_url, str) or not self.base_url.startswith(("http://", "https://")):
            raise RequestValidationError("base_url must be an absolute http(s) URL.")
        if self.recovery_timeout < 0 or self.recovery_max_attempts < 0 or self.recovery_poll_interval < 0:
            raise ValueError("recovery settings must be >= 0")


@dataclass
class Operation:
    """Mutable identity of one caller-visible logical operation."""

    operation_id: str
    idempotency_key: str
    canonical: CanonicalRequest
    request_id: str | None = None
    attempts: int = 0
    replayed: bool = False

    def meta(self, headers: Mapping[str, str] | None = None) -> ResponseMeta:
        return ResponseMeta(
            operation_id=self.operation_id,
            idempotency_key=self.idempotency_key,
            payload_sha256=self.canonical.sha256,
            request_id=self.request_id,
            attempts=self.attempts,
            replayed=self.replayed,
            headers=dict(headers or {}),
        )


@dataclass
class _KeyRecord:
    payload_sha256: str
    operation_id: str
    request_id: str | None = None


@dataclass
class _Inflight:
    kind: str
    operation: Operation
    event: threading.Event = field(default_factory=threading.Event)
    result: Any = None
    error: BaseException | None = None


@dataclass
class _AsyncInflight:
    kind: str
    operation: Operation
    future: asyncio.Future


class _BaseTransport:
    def __init__(self, config: TransportConfig) -> None:
        self.config = config
        self._timeout = resolve_timeout(config.timeout)
        self._keys: dict[str, _KeyRecord] = {}
        self._keys_lock = threading.Lock()

    # ── Identity ────────────────────────────────────────────────────────
    def _begin_operation(self, canonical: CanonicalRequest, idempotency_key: str | None) -> Operation:
        key = new_idempotency_key() if idempotency_key is None else validate_idempotency_key(idempotency_key)
        with self._keys_lock:
            record = self._keys.get(key)
            if record is not None:
                if record.payload_sha256 != canonical.sha256:
                    meta = ResponseMeta(
                        operation_id=record.operation_id,
                        idempotency_key=key,
                        payload_sha256=record.payload_sha256,
                        request_id=record.request_id,
                        attempts=0,
                        replayed=record.request_id is not None,
                    )
                    raise IdempotencyConflictError(
                        "This idempotency key was already used with a different canonical "
                        f"payload (existing sha256={record.payload_sha256}, new sha256={canonical.sha256}). "
                        "Use a new key for a new logical operation; reuse the original key only "
                        "with the identical payload.",
                        operation=meta,
                        request_id=record.request_id,
                    )
                return Operation(
                    operation_id=record.operation_id,
                    idempotency_key=key,
                    canonical=canonical,
                    request_id=record.request_id,
                    replayed=record.request_id is not None,
                )
            operation_id = str(uuid.uuid4())
            self._keys[key] = _KeyRecord(payload_sha256=canonical.sha256, operation_id=operation_id)
            return Operation(operation_id=operation_id, idempotency_key=key, canonical=canonical)

    def _remember_request_id(self, operation: Operation, request_id: str | None) -> None:
        if not request_id:
            return
        operation.request_id = request_id
        with self._keys_lock:
            record = self._keys.get(operation.idempotency_key)
            if record is not None:
                record.request_id = request_id

    # ── Request construction ────────────────────────────────────────────
    def _url(self, path: str) -> str:
        return f"{self.config.base_url.rstrip('/')}/{path.lstrip('/')}"

    def _headers(
        self,
        *,
        operation: Operation | None,
        stream: bool,
        has_body: bool,
    ) -> dict[str, str]:
        headers = dict(self.config.default_headers)
        headers["User-Agent"] = self.config.user_agent
        headers["Accept"] = "text/event-stream" if stream else "application/json"
        if has_body:
            headers["Content-Type"] = "application/json"
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        else:
            raise AuthenticationError(
                "No API key configured. Pass api_key=... or set NINETWOS_API_KEY.",
                code="missing_api_key",
                operation=operation.meta() if operation else None,
            )
        if operation is not None:
            headers["Idempotency-Key"] = operation.idempotency_key
            headers["X-Client-Operation-Id"] = operation.operation_id
        return headers

    def _timeout_for(self, override: float | httpx.Timeout | None) -> httpx.Timeout:
        return self._timeout if override is None else resolve_timeout(override)

    def _build_request(
        self,
        method: str,
        path: str,
        *,
        operation: Operation | None = None,
        content: bytes | None = None,
        params: Mapping[str, Any] | None = None,
        timeout: float | httpx.Timeout | None = None,
        stream: bool = False,
    ) -> httpx.Request:
        return httpx.Request(
            method,
            self._url(path),
            headers=self._headers(operation=operation, stream=stream, has_body=content is not None),
            content=content,
            params=dict(params) if params else None,
            extensions={"timeout": self._timeout_for(timeout).as_dict()},
        )

    @staticmethod
    def _response_request_id(response: httpx.Response) -> str | None:
        return response.headers.get("x-request-id")

    @staticmethod
    def _response_method(response: httpx.Response) -> str:
        try:
            return response.request.method
        except RuntimeError:
            return "POST"

    @staticmethod
    def _decode_error_body(response: httpx.Response) -> Any:
        try:
            return response.json()
        except Exception:  # noqa: BLE001 - fall back to text for non-JSON errors
            try:
                text = response.text
            except Exception:  # noqa: BLE001 - response may be unread/closed
                return None
            return text or None

    def _error_from_response(
        self,
        response: httpx.Response,
        *,
        operation: Operation | None,
        request_id: str | None,
        stream: bool,
    ) -> APIError:
        body = self._decode_error_body(response)
        _, code, _, _, _ = parse_error_body(body)
        decision = classify_status(
            response.status_code,
            code=code,
            method=self._response_method(response),
            stream=stream,
        )
        return build_api_error(
            status_code=response.status_code,
            body=body,
            headers=dict(response.headers),
            request_id=request_id,
            retry_after=parse_retry_after(response.headers),
            operation=operation.meta(response.headers) if operation else None,
            retryable=decision is RetryDecision.RETRY,
            ambiguous=decision is RetryDecision.RECOVER,
        )

    def _transport_error(
        self,
        exc: BaseException,
        *,
        operation: Operation | None,
        method: str,
        stream: bool,
    ) -> APIError:
        decision = classify_exception(exc, method=method, stream=stream)
        cls = APITimeoutError if isinstance(exc, httpx.TimeoutException) else APIConnectionError
        return cls(
            f"{cls.__name__}: {exc}",
            operation=operation.meta() if operation else None,
            request_id=operation.request_id if operation else None,
            retryable=decision is RetryDecision.RETRY,
            ambiguous=decision is RetryDecision.RECOVER,
        )

    @staticmethod
    def _check_recovery_config(config: TransportConfig) -> None:
        if config.recovery_max_attempts == 0:
            raise ValueError("recovery_max_attempts must be > 0 when recovery is enabled")


class SyncTransport(_BaseTransport):
    def __init__(self, config: TransportConfig, http_client: httpx.Client | None = None) -> None:
        super().__init__(config)
        self._client = http_client or httpx.Client(timeout=self._timeout)
        self._owns_client = http_client is None
        self._inflight: dict[str, _Inflight] = {}
        self._inflight_condition = threading.Condition()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    # ── In-flight coalescing for concurrent duplicates ──────────────────
    def _begin_inflight(self, operation: Operation, kind: str) -> tuple[bool, _Inflight]:
        with self._inflight_condition:
            existing = self._inflight.get(operation.idempotency_key)
            if existing is not None:
                return False, existing
            record = _Inflight(kind=kind, operation=operation)
            self._inflight[operation.idempotency_key] = record
            return True, record

    @staticmethod
    def _wait_inflight(record: _Inflight) -> Any:
        record.event.wait()
        if record.error is not None:
            raise record.error
        return record.result

    def _finish_inflight(self, record: _Inflight, result: Any, error: BaseException | None) -> None:
        with self._inflight_condition:
            if self._inflight.get(record.operation.idempotency_key) is record:
                del self._inflight[record.operation.idempotency_key]
        record.result = result
        record.error = error
        record.event.set()

    # ── Public transport operations ─────────────────────────────────────
    def chat_completion(
        self,
        canonical: CanonicalRequest,
        idempotency_key: str | None,
        *,
        timeout: float | httpx.Timeout | None = None,
        max_retries: int | None = None,
    ) -> ChatCompletion:
        operation = self._begin_operation(canonical, idempotency_key)
        owner, record = self._begin_inflight(operation, "completion")
        if not owner:
            if record.kind == "stream":
                raise RequestInProgressError(
                    "A streaming operation with this idempotency key is already in progress "
                    "in this client. Wait for it to finish or use a different key.",
                    operation=operation.meta(),
                    request_id=record.operation.request_id,
                )
            return self._wait_inflight(record)
        try:
            result = self._chat_completion_attempts(
                operation, timeout=timeout, max_retries=max_retries
            )
        except BaseException as exc:
            self._finish_inflight(record, None, exc)
            raise
        self._finish_inflight(record, result, None)
        return result

    def chat_stream(
        self,
        canonical: CanonicalRequest,
        idempotency_key: str | None,
        *,
        timeout: float | httpx.Timeout | None = None,
        max_retries: int | None = None,
    ) -> Stream:
        operation = self._begin_operation(canonical, idempotency_key)
        owner, record = self._begin_inflight(operation, "stream")
        if not owner:
            raise RequestInProgressError(
                "An operation with this idempotency key is already in progress in this client. "
                "Wait for it to finish or use a different key.",
                operation=operation.meta(),
                request_id=record.operation.request_id,
            )
        try:
            result = self._chat_stream_attempts(operation, timeout=timeout, max_retries=max_retries)
        except BaseException as exc:
            self._finish_inflight(record, None, exc)
            raise
        # The local in-flight guard only covers connection/headers. Once the
        # Stream is returned, ownership belongs to the caller; subsequent
        # same-key calls go to the server's idempotent replay path.
        self._finish_inflight(record, result, None)
        return result

    def models(self, *, timeout: float | httpx.Timeout | None = None) -> ModelList:
        data, meta = self._get_json("/v1/models", timeout=timeout)
        return _model_list_from_response(data, meta)

    def account_request(
        self,
        method: str,
        path: str,
        *,
        body: Mapping[str, Any] | None = None,
        params: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> Mapping[str, Any]:
        """Send an authenticated account/control-plane request.

        Agent and workspace records are account-scoped rather than inference
        operations. They still use the same origin allowlist, credential and
        error mapping, but do not create a financial/idempotency operation.
        """
        content = None if body is None else json.dumps(body, separators=(",", ":")).encode("utf-8")
        request = self._build_request(
            method, path, content=content, params=params, timeout=timeout
        )
        if idempotency_key is not None:
            request.headers["Idempotency-Key"] = validate_idempotency_key(idempotency_key)
        try:
            response = self._client.send(request)
        except Exception as exc:
            raise self._transport_error(exc, operation=None, method=method, stream=False) from exc
        request_id = self._response_request_id(response)
        payload = self._decode_error_body(response)
        if 200 <= response.status_code < 300:
            if not isinstance(payload, Mapping):
                raise APIResponseError(
                    "Expected a JSON object response.",
                    status_code=response.status_code,
                    request_id=request_id,
                )
            return payload
        raise self._error_from_response(
            response, operation=None, request_id=request_id, stream=False
        )

    def status(self, *, timeout: float | httpx.Timeout | None = None) -> ServiceStatus:
        data, meta = self._get_json("/api/v1/status", timeout=timeout)
        return ServiceStatus.from_dict(data, meta)

    def request_state(
        self, request_id: str, *, timeout: float | httpx.Timeout | None = None
    ) -> RequestState:
        if not isinstance(request_id, str) or not request_id:
            raise RequestValidationError("request_id must be a non-empty string.")
        path = f"/v1/requests/{quote(request_id, safe='')}"
        data, meta = self._get_json(path, timeout=timeout)
        return RequestState.from_dict(data, meta)

    def usage(
        self,
        *,
        from_date: str | None = None,
        to_date: str | None = None,
        key: str | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> UsageList:
        params: dict[str, str] = {}
        if from_date is not None:
            params["from"] = from_date
        if to_date is not None:
            params["to"] = to_date
        if key is not None:
            params["key"] = key
        data, meta = self._get_json("/v1/usage", params=params, timeout=timeout)
        return UsageList.from_dict(data, meta)

    # ── GET retry loop ──────────────────────────────────────────────────
    def _get_json(
        self,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        timeout: float | httpx.Timeout | None = None,
        max_retries: int | None = None,
    ) -> tuple[Mapping[str, Any], ResponseMeta]:
        policy = self.config.retry_policy
        retries = policy.max_retries if max_retries is None else max_retries
        retry_number = 0
        attempt = 0
        while True:
            attempt += 1
            request = self._build_request("GET", path, params=params, timeout=timeout)
            try:
                response = self._client.send(request)
            except Exception as exc:
                decision = classify_exception(exc, method="GET", stream=False)
                if decision is RetryDecision.RETRY and retry_number < retries:
                    retry_number += 1
                    sleep_for_retry(policy, retry_number, None)
                    continue
                raise self._transport_error(exc, operation=None, method="GET", stream=False) from exc
            request_id = self._response_request_id(response)
            if 200 <= response.status_code < 300:
                body = self._decode_error_body(response)
                if not isinstance(body, Mapping):
                    raise APIResponseError(
                        "Expected a JSON object response.",
                        status_code=response.status_code,
                        request_id=request_id,
                    )
                meta = ResponseMeta(
                    operation_id=None,
                    idempotency_key=None,
                    payload_sha256=None,
                    request_id=request_id,
                    attempts=attempt,
                    headers=dict(response.headers),
                )
                return body, meta
            error = self._error_from_response(
                response, operation=None, request_id=request_id, stream=False
            )
            decision = classify_status(
                response.status_code,
                code=error.code,
                method="GET",
                stream=False,
            )
            if decision is RetryDecision.RETRY and retry_number < retries:
                retry_number += 1
                sleep_for_retry(policy, retry_number, error.retry_after)
                continue
            raise error

    # ── Non-streaming chat ──────────────────────────────────────────────
    def _chat_completion_attempts(
        self,
        operation: Operation,
        *,
        timeout: float | httpx.Timeout | None,
        max_retries: int | None,
    ) -> ChatCompletion:
        policy = self.config.retry_policy
        retries = policy.max_retries if max_retries is None else max_retries
        retry_number = 0
        while True:
            try:
                response = self._send_chat(operation, timeout=timeout, stream=False)
            except Exception as exc:
                decision = classify_exception(exc, method="POST", stream=False)
                if decision is RetryDecision.RETRY and retry_number < retries:
                    retry_number += 1
                    sleep_for_retry(policy, retry_number, None)
                    continue
                if decision is RetryDecision.RECOVER:
                    if self.config.recovery_enabled:
                        return self._recover(operation, operation.request_id, exc, timeout=timeout)
                    raise OutcomeUnknownError(
                        "The request may have executed, but recovery is disabled and no "
                        "authoritative outcome is available. Do not retry with a new "
                        "idempotency key; reconcile with client.requests.retrieve() and "
                        "client.usage.list().",
                        operation=operation.meta(),
                        request_id=operation.request_id,
                        last_error=exc,
                    ) from exc
                raise self._transport_error(exc, operation=operation, method="POST", stream=False) from exc

            request_id = self._response_request_id(response)
            self._remember_request_id(operation, request_id)
            if 200 <= response.status_code < 300:
                return self._parse_chat_completion(response, operation)

            error = self._error_from_response(
                response, operation=operation, request_id=request_id, stream=False
            )
            decision = classify_status(
                response.status_code, code=error.code, method="POST", stream=False
            )
            if decision is RetryDecision.RETRY and retry_number < retries:
                retry_number += 1
                sleep_for_retry(policy, retry_number, error.retry_after)
                continue
            if decision is RetryDecision.RECOVER:
                if self.config.recovery_enabled:
                    return self._recover(operation, error.request_id, error, timeout=timeout)
                raise OutcomeUnknownError(
                    "The request may have executed, but recovery is disabled and no "
                    "authoritative outcome is available. Do not retry with a new "
                    "idempotency key; reconcile with client.requests.retrieve() and "
                    "client.usage.list().",
                    operation=operation.meta(),
                    request_id=error.request_id,
                    last_error=error,
                ) from error
            raise error

    def _send_chat(
        self,
        operation: Operation,
        *,
        timeout: float | httpx.Timeout | None,
        stream: bool,
    ) -> httpx.Response:
        operation.attempts += 1
        request = self._build_request(
            "POST",
            "/v1/chat/completions",
            operation=operation,
            content=operation.canonical.body,
            timeout=timeout,
            stream=stream,
        )
        return self._client.send(request, stream=stream)

    def _parse_chat_completion(
        self, response: httpx.Response, operation: Operation
    ) -> ChatCompletion:
        body = self._decode_error_body(response)
        if not isinstance(body, Mapping):
            raise APIResponseError(
                "Expected a chat completion JSON object.",
                status_code=response.status_code,
                request_id=operation.request_id,
                operation=operation.meta(response.headers),
            )
        if isinstance(body.get("error"), Mapping):
            raise APIResponseError(
                "Server returned an error object with a success status.",
                status_code=response.status_code,
                request_id=operation.request_id,
                operation=operation.meta(response.headers),
                body=body,
            )
        completion = ChatCompletion.from_dict(body, operation.meta(response.headers))
        if not operation.request_id and completion.id:
            self._remember_request_id(operation, completion.id)
        return completion

    # ── Ambiguous post-dispatch recovery ────────────────────────────────
    def _recover(
        self,
        operation: Operation,
        request_id: str | None,
        cause: BaseException,
        *,
        timeout: float | httpx.Timeout | None,
    ) -> ChatCompletion:
        """Recover without ever creating a second logical execution.

        Strategy: replay the identical canonical payload with the identical
        idempotency key (the gateway deduplicates and returns the stored
        response), and consult the authoritative request-status endpoint
        when the replay reports in-progress. If no authoritative answer is
        available within the bounded budget, raise ``OutcomeUnknownError``.
        """

        config = self.config
        deadline = time.monotonic() + config.recovery_timeout
        attempts = 0
        last_status: str | None = None
        request_id = request_id or operation.request_id

        while attempts < config.recovery_max_attempts and time.monotonic() < deadline:
            attempts += 1
            if request_id:
                state = self._safe_request_state(request_id, timeout=timeout)
                if state is not None:
                    last_status = state.status
                    if state.status in ("failed", "cancelled"):
                        code = f"execution_{state.status}"
                        raise ServiceUnavailableError(
                            f"Request {request_id} reached terminal state '{state.status}': "
                            f"{state.status_detail}",
                            code=code,
                            status_code=503,
                            request_id=request_id,
                            operation=operation.meta(),
                        )
                    if state.status == "requires_review":
                        raise OutcomeUnknownError(
                            "The server cannot yet provide an authoritative outcome for "
                            f"request {request_id} (status=requires_review). It was not "
                            "re-executed. Reconcile with client.requests.retrieve() and "
                            "client.usage.list() before any manual replay.",
                            operation=operation.meta(),
                            request_id=request_id,
                            request_status=state.status,
                            last_error=cause,
                        )
                    # completed / queued / processing: continue to replay.

            try:
                result = self._replay_completion(operation, timeout=timeout)
                operation.replayed = True
                return result
            except RequestInProgressError as exc:
                if exc.request_id:
                    request_id = exc.request_id
                    self._remember_request_id(operation, request_id)
            except (IdempotencyConflictError, TerminalOutcomeError, InferenceUnavailableError):
                raise
            except OutcomeUnknownError as exc:
                if exc.request_id:
                    request_id = exc.request_id
                    self._remember_request_id(operation, request_id)
                last_status = exc.request_status or last_status
            except APIStatusError as exc:
                if exc.request_id:
                    request_id = exc.request_id
                    self._remember_request_id(operation, request_id)
                if exc.status_code == 404:
                    request_id = None
                elif exc.status_code is not None and exc.status_code < 500 and exc.status_code != 429:
                    raise
            except (APIConnectionError, APITimeoutError):
                # A replay is idempotent; a transport failure while trying to
                # recover remains ambiguous but does not create new work.
                pass

            if time.monotonic() < deadline:
                self._recovery_sleep(config.recovery_poll_interval)

        raise OutcomeUnknownError(
            "The request may have executed, but no authoritative outcome could be "
            "recovered within the configured budget. Do not retry with a new "
            "idempotency key. Use client.requests.retrieve() and client.usage.list() "
            "to reconcile the server-side execution and charge.",
            operation=operation.meta(),
            request_id=request_id or operation.request_id,
            request_status=last_status,
            last_error=cause,
        )

    def _safe_request_state(
        self, request_id: str, *, timeout: float | httpx.Timeout | None
    ) -> RequestState | None:
        try:
            return self.request_state(request_id, timeout=timeout)
        except APIStatusError as exc:
            if exc.status_code in (401, 403):
                raise
            return None
        except (APIConnectionError, APITimeoutError):
            return None

    def _replay_completion(
        self,
        operation: Operation,
        *,
        timeout: float | httpx.Timeout | None,
    ) -> ChatCompletion:
        response = self._send_chat(operation, timeout=timeout, stream=False)
        request_id = self._response_request_id(response)
        self._remember_request_id(operation, request_id)
        if 200 <= response.status_code < 300:
            operation.replayed = True
            return self._parse_chat_completion(response, operation)
        error = self._error_from_response(
            response, operation=operation, request_id=request_id, stream=False
        )
        raise error

    @staticmethod
    def _recovery_sleep(seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)

    # ── Streaming ───────────────────────────────────────────────────────
    def _chat_stream_attempts(
        self,
        operation: Operation,
        *,
        timeout: float | httpx.Timeout | None,
        max_retries: int | None,
    ) -> Stream:
        policy = self.config.retry_policy
        retries = policy.max_retries if max_retries is None else max_retries
        retry_number = 0
        while True:
            try:
                response = self._send_chat(operation, timeout=timeout, stream=True)
            except Exception as exc:
                decision = classify_exception(exc, method="POST", stream=True)
                if decision is RetryDecision.RETRY and retry_number < retries:
                    retry_number += 1
                    sleep_for_retry(policy, retry_number, None)
                    continue
                if decision is RetryDecision.RECOVER:
                    raise self._stream_outcome_error(
                        operation, operation.request_id, exc, timeout=timeout
                    ) from exc
                raise self._transport_error(exc, operation=operation, method="POST", stream=True) from exc

            request_id = self._response_request_id(response)
            self._remember_request_id(operation, request_id)
            if 200 <= response.status_code < 300:
                content_type = response.headers.get("content-type", "").lower()
                if not content_type.startswith("text/event-stream"):
                    response.read()
                return self._parse_stream_response(response, operation)

            response.read()
            error = self._error_from_response(
                response, operation=operation, request_id=request_id, stream=True
            )
            decision = classify_status(
                response.status_code, code=error.code, method="POST", stream=True
            )
            if decision is RetryDecision.RETRY and retry_number < retries:
                retry_number += 1
                sleep_for_retry(policy, retry_number, error.retry_after)
                continue
            if decision is RetryDecision.RECOVER:
                raise self._stream_outcome_error(
                    operation, error.request_id, error, timeout=timeout
                )
            raise error

    def _parse_stream_response(self, response: httpx.Response, operation: Operation) -> Stream:
        content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        meta = operation.meta(response.headers)
        if content_type == "text/event-stream":
            return Stream(response, meta)

        # Non-SSE success responses (completed replay) must be read before
        # JSON parsing when the request was sent with stream=True.
        response.read()
        # A same-key replay of a completed streaming request is returned by
        # the gateway as a normal JSON chat.completion. Surface it as a
        # single-chunk replay; never re-execute and never pretend it is a
        # live SSE stream.
        body = self._decode_error_body(response)
        if isinstance(body, Mapping) and not isinstance(body.get("error"), Mapping):
            completion = ChatCompletion.from_dict(body, meta)
            if not operation.request_id and completion.id:
                self._remember_request_id(operation, completion.id)
            operation.replayed = True
            return Stream.from_completion(completion, operation.meta(response.headers))
        raise UnexpectedResponseError(
            f"Expected text/event-stream but received Content-Type '{content_type or 'unknown'}'.",
            status_code=response.status_code,
            request_id=operation.request_id,
            operation=meta,
            body=body,
        )

    def _stream_outcome_error(
        self,
        operation: Operation,
        request_id: str | None,
        cause: BaseException,
        *,
        timeout: float | httpx.Timeout | None,
    ) -> APIError:
        """Resolve a lost stream by status lookup only; never restart it."""

        request_id = request_id or operation.request_id
        state: RequestState | None = None
        if request_id:
            state = self._safe_request_state(request_id, timeout=timeout)
        if state is not None:
            if state.status in ("failed", "cancelled"):
                return ServiceUnavailableError(
                    f"Request {request_id} reached terminal state '{state.status}': "
                    f"{state.status_detail}. The stream was not restarted.",
                    code=f"execution_{state.status}",
                    status_code=503,
                    request_id=request_id,
                    operation=operation.meta(),
                )
            if state.status == "completed":
                return OutcomeUnknownError(
                    "The server reports this streaming request completed, but the "
                    "response stream was lost and was not restarted. Replay the same "
                    "idempotency key to retrieve the stored completion, or reconcile "
                    "with client.usage.list().",
                    operation=operation.meta(),
                    request_id=request_id,
                    request_status=state.status,
                    last_error=cause,
                )
            return OutcomeUnknownError(
                "The streaming request outcome is not authoritative "
                f"(status={state.status}). It was not restarted. Use "
                "client.requests.retrieve() and client.usage.list() before any "
                "manual replay.",
                operation=operation.meta(),
                request_id=request_id,
                request_status=state.status,
                last_error=cause,
            )
        return OutcomeUnknownError(
            "The streaming request may have executed, but its response was lost and "
            "no authoritative status is available. It was not restarted. Do not retry "
            "with a new idempotency key; reconcile with client.requests.retrieve() "
            "and client.usage.list().",
            operation=operation.meta(),
            request_id=request_id,
            request_status=None,
            last_error=cause,
        )


class AsyncTransport(_BaseTransport):
    def __init__(self, config: TransportConfig, http_client: httpx.AsyncClient | None = None) -> None:
        super().__init__(config)
        self._client = http_client or httpx.AsyncClient(timeout=self._timeout)
        self._owns_client = http_client is None
        self._inflight: dict[str, _AsyncInflight] = {}
        # A plain lock is sufficient: the critical sections are synchronous
        # and never await. Futures are created on the caller's running loop.
        self._inflight_lock = threading.Lock()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def _begin_inflight(self, operation: Operation, kind: str) -> tuple[bool, _AsyncInflight]:
        with self._inflight_lock:
            existing = self._inflight.get(operation.idempotency_key)
            if existing is not None:
                return False, existing
            future = asyncio.get_running_loop().create_future()
            record = _AsyncInflight(kind=kind, operation=operation, future=future)
            self._inflight[operation.idempotency_key] = record
            return True, record

    @staticmethod
    async def _wait_inflight(record: _AsyncInflight) -> Any:
        result, error = await asyncio.shield(record.future)
        if error is not None:
            raise error
        return result

    async def _finish_inflight(
        self, record: _AsyncInflight, result: Any, error: BaseException | None
    ) -> None:
        with self._inflight_lock:
            if self._inflight.get(record.operation.idempotency_key) is record:
                del self._inflight[record.operation.idempotency_key]
        if not record.future.done():
            record.future.set_result((result, error))

    async def chat_completion(
        self,
        canonical: CanonicalRequest,
        idempotency_key: str | None,
        *,
        timeout: float | httpx.Timeout | None = None,
        max_retries: int | None = None,
    ) -> ChatCompletion:
        operation = self._begin_operation(canonical, idempotency_key)
        owner, record = await self._begin_inflight(operation, "completion")
        if not owner:
            if record.kind == "stream":
                raise RequestInProgressError(
                    "A streaming operation with this idempotency key is already in progress "
                    "in this client. Wait for it to finish or use a different key.",
                    operation=operation.meta(),
                    request_id=record.operation.request_id,
                )
            return await self._wait_inflight(record)
        try:
            result = await self._chat_completion_attempts(
                operation, timeout=timeout, max_retries=max_retries
            )
        except BaseException as exc:
            await self._finish_inflight(record, None, exc)
            raise
        await self._finish_inflight(record, result, None)
        return result

    async def chat_stream(
        self,
        canonical: CanonicalRequest,
        idempotency_key: str | None,
        *,
        timeout: float | httpx.Timeout | None = None,
        max_retries: int | None = None,
    ) -> AsyncStream:
        operation = self._begin_operation(canonical, idempotency_key)
        owner, record = await self._begin_inflight(operation, "stream")
        if not owner:
            raise RequestInProgressError(
                "An operation with this idempotency key is already in progress in this client. "
                "Wait for it to finish or use a different key.",
                operation=operation.meta(),
                request_id=record.operation.request_id,
            )
        try:
            result = await self._chat_stream_attempts(operation, timeout=timeout, max_retries=max_retries)
        except BaseException as exc:
            await self._finish_inflight(record, None, exc)
            raise
        await self._finish_inflight(record, result, None)
        return result

    async def models(self, *, timeout: float | httpx.Timeout | None = None) -> ModelList:
        data, meta = await self._get_json("/v1/models", timeout=timeout)
        return _model_list_from_response(data, meta)

    async def account_request(
        self,
        method: str,
        path: str,
        *,
        body: Mapping[str, Any] | None = None,
        params: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> Mapping[str, Any]:
        """Async counterpart to :meth:`SyncTransport.account_request`."""
        content = None if body is None else json.dumps(body, separators=(",", ":")).encode("utf-8")
        request = self._build_request(
            method, path, content=content, params=params, timeout=timeout
        )
        if idempotency_key is not None:
            request.headers["Idempotency-Key"] = validate_idempotency_key(idempotency_key)
        try:
            response = await self._client.send(request)
        except Exception as exc:
            raise self._transport_error(exc, operation=None, method=method, stream=False) from exc
        request_id = self._response_request_id(response)
        payload = self._decode_error_body(response)
        if 200 <= response.status_code < 300:
            if not isinstance(payload, Mapping):
                raise APIResponseError(
                    "Expected a JSON object response.",
                    status_code=response.status_code,
                    request_id=request_id,
                )
            return payload
        raise self._error_from_response(
            response, operation=None, request_id=request_id, stream=False
        )

    async def status(self, *, timeout: float | httpx.Timeout | None = None) -> ServiceStatus:
        data, meta = await self._get_json("/api/v1/status", timeout=timeout)
        return ServiceStatus.from_dict(data, meta)

    async def request_state(
        self, request_id: str, *, timeout: float | httpx.Timeout | None = None
    ) -> RequestState:
        if not isinstance(request_id, str) or not request_id:
            raise RequestValidationError("request_id must be a non-empty string.")
        path = f"/v1/requests/{quote(request_id, safe='')}"
        data, meta = await self._get_json(path, timeout=timeout)
        return RequestState.from_dict(data, meta)

    async def usage(
        self,
        *,
        from_date: str | None = None,
        to_date: str | None = None,
        key: str | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> UsageList:
        params: dict[str, str] = {}
        if from_date is not None:
            params["from"] = from_date
        if to_date is not None:
            params["to"] = to_date
        if key is not None:
            params["key"] = key
        data, meta = await self._get_json("/v1/usage", params=params, timeout=timeout)
        return UsageList.from_dict(data, meta)

    async def _get_json(
        self,
        path: str,
        *,
        params: Mapping[str, Any] | None = None,
        timeout: float | httpx.Timeout | None = None,
        max_retries: int | None = None,
    ) -> tuple[Mapping[str, Any], ResponseMeta]:
        policy = self.config.retry_policy
        retries = policy.max_retries if max_retries is None else max_retries
        retry_number = 0
        attempt = 0
        while True:
            attempt += 1
            request = self._build_request("GET", path, params=params, timeout=timeout)
            try:
                response = await self._client.send(request)
            except Exception as exc:
                decision = classify_exception(exc, method="GET", stream=False)
                if decision is RetryDecision.RETRY and retry_number < retries:
                    retry_number += 1
                    await self._sleep(policy, retry_number, None)
                    continue
                raise self._transport_error(exc, operation=None, method="GET", stream=False) from exc
            request_id = self._response_request_id(response)
            if 200 <= response.status_code < 300:
                body = self._decode_error_body(response)
                if not isinstance(body, Mapping):
                    raise APIResponseError(
                        "Expected a JSON object response.",
                        status_code=response.status_code,
                        request_id=request_id,
                    )
                meta = ResponseMeta(
                    operation_id=None,
                    idempotency_key=None,
                    payload_sha256=None,
                    request_id=request_id,
                    attempts=attempt,
                    headers=dict(response.headers),
                )
                return body, meta
            error = self._error_from_response(
                response, operation=None, request_id=request_id, stream=False
            )
            decision = classify_status(
                response.status_code,
                code=error.code,
                method="GET",
                stream=False,
            )
            if decision is RetryDecision.RETRY and retry_number < retries:
                retry_number += 1
                await self._sleep(policy, retry_number, error.retry_after)
                continue
            raise error

    async def _chat_completion_attempts(
        self,
        operation: Operation,
        *,
        timeout: float | httpx.Timeout | None,
        max_retries: int | None,
    ) -> ChatCompletion:
        policy = self.config.retry_policy
        retries = policy.max_retries if max_retries is None else max_retries
        retry_number = 0
        while True:
            try:
                response = await self._send_chat(operation, timeout=timeout, stream=False)
            except Exception as exc:
                decision = classify_exception(exc, method="POST", stream=False)
                if decision is RetryDecision.RETRY and retry_number < retries:
                    retry_number += 1
                    await self._sleep(policy, retry_number, None)
                    continue
                if decision is RetryDecision.RECOVER:
                    if self.config.recovery_enabled:
                        return await self._recover(operation, operation.request_id, exc, timeout=timeout)
                    raise OutcomeUnknownError(
                        "The request may have executed, but recovery is disabled and no "
                        "authoritative outcome is available. Do not retry with a new "
                        "idempotency key; reconcile with client.requests.retrieve() and "
                        "client.usage.list().",
                        operation=operation.meta(),
                        request_id=operation.request_id,
                        last_error=exc,
                    ) from exc
                raise self._transport_error(exc, operation=operation, method="POST", stream=False) from exc

            request_id = self._response_request_id(response)
            self._remember_request_id(operation, request_id)
            if 200 <= response.status_code < 300:
                return self._parse_chat_completion(response, operation)

            error = self._error_from_response(
                response, operation=operation, request_id=request_id, stream=False
            )
            decision = classify_status(
                response.status_code, code=error.code, method="POST", stream=False
            )
            if decision is RetryDecision.RETRY and retry_number < retries:
                retry_number += 1
                await self._sleep(policy, retry_number, error.retry_after)
                continue
            if decision is RetryDecision.RECOVER:
                if self.config.recovery_enabled:
                    return await self._recover(operation, error.request_id, error, timeout=timeout)
                raise OutcomeUnknownError(
                    "The request may have executed, but recovery is disabled and no "
                    "authoritative outcome is available. Do not retry with a new "
                    "idempotency key; reconcile with client.requests.retrieve() and "
                    "client.usage.list().",
                    operation=operation.meta(),
                    request_id=error.request_id,
                    last_error=error,
                ) from error
            raise error

    async def _send_chat(
        self,
        operation: Operation,
        *,
        timeout: float | httpx.Timeout | None,
        stream: bool,
    ) -> httpx.Response:
        operation.attempts += 1
        request = self._build_request(
            "POST",
            "/v1/chat/completions",
            operation=operation,
            content=operation.canonical.body,
            timeout=timeout,
            stream=stream,
        )
        return await self._client.send(request, stream=stream)

    def _parse_chat_completion(
        self, response: httpx.Response, operation: Operation
    ) -> ChatCompletion:
        body = self._decode_error_body(response)
        if not isinstance(body, Mapping):
            raise APIResponseError(
                "Expected a chat completion JSON object.",
                status_code=response.status_code,
                request_id=operation.request_id,
                operation=operation.meta(response.headers),
            )
        if isinstance(body.get("error"), Mapping):
            raise APIResponseError(
                "Server returned an error object with a success status.",
                status_code=response.status_code,
                request_id=operation.request_id,
                operation=operation.meta(response.headers),
                body=body,
            )
        completion = ChatCompletion.from_dict(body, operation.meta(response.headers))
        if not operation.request_id and completion.id:
            self._remember_request_id(operation, completion.id)
        return completion

    async def _recover(
        self,
        operation: Operation,
        request_id: str | None,
        cause: BaseException,
        *,
        timeout: float | httpx.Timeout | None,
    ) -> ChatCompletion:
        config = self.config
        deadline = time.monotonic() + config.recovery_timeout
        attempts = 0
        last_status: str | None = None
        request_id = request_id or operation.request_id

        while attempts < config.recovery_max_attempts and time.monotonic() < deadline:
            attempts += 1
            if request_id:
                state = await self._safe_request_state(request_id, timeout=timeout)
                if state is not None:
                    last_status = state.status
                    if state.status in ("failed", "cancelled"):
                        code = f"execution_{state.status}"
                        raise ServiceUnavailableError(
                            f"Request {request_id} reached terminal state '{state.status}': "
                            f"{state.status_detail}",
                            code=code,
                            status_code=503,
                            request_id=request_id,
                            operation=operation.meta(),
                        )
                    if state.status == "requires_review":
                        raise OutcomeUnknownError(
                            "The server cannot yet provide an authoritative outcome for "
                            f"request {request_id} (status=requires_review). It was not "
                            "re-executed. Reconcile with client.requests.retrieve() and "
                            "client.usage.list() before any manual replay.",
                            operation=operation.meta(),
                            request_id=request_id,
                            request_status=state.status,
                            last_error=cause,
                        )

            try:
                result = await self._replay_completion(operation, timeout=timeout)
                operation.replayed = True
                return result
            except RequestInProgressError as exc:
                if exc.request_id:
                    request_id = exc.request_id
                    self._remember_request_id(operation, request_id)
            except (IdempotencyConflictError, TerminalOutcomeError, InferenceUnavailableError):
                raise
            except OutcomeUnknownError as exc:
                if exc.request_id:
                    request_id = exc.request_id
                    self._remember_request_id(operation, request_id)
                last_status = exc.request_status or last_status
            except APIStatusError as exc:
                if exc.request_id:
                    request_id = exc.request_id
                    self._remember_request_id(operation, request_id)
                if exc.status_code == 404:
                    request_id = None
                elif exc.status_code is not None and exc.status_code < 500 and exc.status_code != 429:
                    raise
            except (APIConnectionError, APITimeoutError):
                pass

            if time.monotonic() < deadline:
                await self._recovery_sleep(config.recovery_poll_interval)

        raise OutcomeUnknownError(
            "The request may have executed, but no authoritative outcome could be "
            "recovered within the configured budget. Do not retry with a new "
            "idempotency key. Use client.requests.retrieve() and client.usage.list() "
            "to reconcile the server-side execution and charge.",
            operation=operation.meta(),
            request_id=request_id or operation.request_id,
            request_status=last_status,
            last_error=cause,
        )

    async def _safe_request_state(
        self, request_id: str, *, timeout: float | httpx.Timeout | None
    ) -> RequestState | None:
        try:
            return await self.request_state(request_id, timeout=timeout)
        except APIStatusError as exc:
            if exc.status_code in (401, 403):
                raise
            return None
        except (APIConnectionError, APITimeoutError):
            return None

    async def _replay_completion(
        self,
        operation: Operation,
        *,
        timeout: float | httpx.Timeout | None,
    ) -> ChatCompletion:
        response = await self._send_chat(operation, timeout=timeout, stream=False)
        request_id = self._response_request_id(response)
        self._remember_request_id(operation, request_id)
        if 200 <= response.status_code < 300:
            operation.replayed = True
            return self._parse_chat_completion(response, operation)
        error = self._error_from_response(
            response, operation=operation, request_id=request_id, stream=False
        )
        raise error

    @staticmethod
    async def _sleep(policy: RetryPolicy, retry_number: int, retry_after: float | None) -> None:
        delay = policy.backoff(retry_number)
        if retry_after is not None and policy.respect_retry_after:
            delay = min(max(delay, retry_after), policy.max_retry_after)
        if delay > 0:
            await asyncio.sleep(delay)

    @staticmethod
    async def _recovery_sleep(seconds: float) -> None:
        if seconds > 0:
            await asyncio.sleep(seconds)

    async def _chat_stream_attempts(
        self,
        operation: Operation,
        *,
        timeout: float | httpx.Timeout | None,
        max_retries: int | None,
    ) -> AsyncStream:
        policy = self.config.retry_policy
        retries = policy.max_retries if max_retries is None else max_retries
        retry_number = 0
        while True:
            try:
                response = await self._send_chat(operation, timeout=timeout, stream=True)
            except Exception as exc:
                decision = classify_exception(exc, method="POST", stream=True)
                if decision is RetryDecision.RETRY and retry_number < retries:
                    retry_number += 1
                    await self._sleep(policy, retry_number, None)
                    continue
                if decision is RetryDecision.RECOVER:
                    raise await self._stream_outcome_error(
                        operation, operation.request_id, exc, timeout=timeout
                    ) from exc
                raise self._transport_error(exc, operation=operation, method="POST", stream=True) from exc

            request_id = self._response_request_id(response)
            self._remember_request_id(operation, request_id)
            if 200 <= response.status_code < 300:
                content_type = response.headers.get("content-type", "").lower()
                if not content_type.startswith("text/event-stream"):
                    await response.aread()
                return self._parse_stream_response(response, operation)

            await response.aread()
            error = self._error_from_response(
                response, operation=operation, request_id=request_id, stream=True
            )
            decision = classify_status(
                response.status_code, code=error.code, method="POST", stream=True
            )
            if decision is RetryDecision.RETRY and retry_number < retries:
                retry_number += 1
                await self._sleep(policy, retry_number, error.retry_after)
                continue
            if decision is RetryDecision.RECOVER:
                raise await self._stream_outcome_error(
                    operation, error.request_id, error, timeout=timeout
                )
            raise error

    def _parse_stream_response(self, response: httpx.Response, operation: Operation) -> AsyncStream:
        content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
        meta = operation.meta(response.headers)
        if content_type == "text/event-stream":
            return AsyncStream(response, meta)

        body = self._decode_error_body(response)
        if isinstance(body, Mapping) and not isinstance(body.get("error"), Mapping):
            completion = ChatCompletion.from_dict(body, meta)
            if not operation.request_id and completion.id:
                self._remember_request_id(operation, completion.id)
            operation.replayed = True
            return AsyncStream.from_completion(completion, operation.meta(response.headers))
        raise UnexpectedResponseError(
            f"Expected text/event-stream but received Content-Type '{content_type or 'unknown'}'.",
            status_code=response.status_code,
            request_id=operation.request_id,
            operation=meta,
            body=body,
        )

    async def _stream_outcome_error(
        self,
        operation: Operation,
        request_id: str | None,
        cause: BaseException,
        *,
        timeout: float | httpx.Timeout | None,
    ) -> APIError:
        request_id = request_id or operation.request_id
        state: RequestState | None = None
        if request_id:
            state = await self._safe_request_state(request_id, timeout=timeout)
        if state is not None:
            if state.status in ("failed", "cancelled"):
                return ServiceUnavailableError(
                    f"Request {request_id} reached terminal state '{state.status}': "
                    f"{state.status_detail}. The stream was not restarted.",
                    code=f"execution_{state.status}",
                    status_code=503,
                    request_id=request_id,
                    operation=operation.meta(),
                )
            if state.status == "completed":
                return OutcomeUnknownError(
                    "The server reports this streaming request completed, but the "
                    "response stream was lost and was not restarted. Replay the same "
                    "idempotency key to retrieve the stored completion, or reconcile "
                    "with client.usage.list().",
                    operation=operation.meta(),
                    request_id=request_id,
                    request_status=state.status,
                    last_error=cause,
                )
            return OutcomeUnknownError(
                "The streaming request outcome is not authoritative "
                f"(status={state.status}). It was not restarted. Use "
                "client.requests.retrieve() and client.usage.list() before any "
                "manual replay.",
                operation=operation.meta(),
                request_id=request_id,
                request_status=state.status,
                last_error=cause,
            )
        return OutcomeUnknownError(
            "The streaming request may have executed, but its response was lost and "
            "no authoritative status is available. It was not restarted. Do not retry "
            "with a new idempotency key; reconcile with client.requests.retrieve() "
            "and client.usage.list().",
            operation=operation.meta(),
            request_id=request_id,
            request_status=None,
            last_error=cause,
        )