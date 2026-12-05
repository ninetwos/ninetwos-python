"""Normalized exceptions for the NineTwo's SDK.

All server error shapes are reduced to one hierarchy. Callers can catch
``APIStatusError`` for HTTP failures, ``APIConnectionError`` for transport
failures, ``OutcomeUnknownError`` when a request may have executed but no
authoritative result can be obtained, and ``StreamInterruptedError`` when an
established SSE stream ended without a verified terminal marker.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ._types import ResponseMeta


class NinetwosError(Exception):
    """Base class for every SDK error."""


@dataclass(frozen=True)
class ErrorDetail:
    """Normalized view of a server error response."""

    message: str
    code: str | None
    type: str | None
    param: str | None
    status_code: int | None
    request_id: str | None
    retry_after: float | None
    details: Mapping[str, Any] | None = None
    body: Any = field(default=None, repr=False)
    headers: Mapping[str, str] = field(default_factory=dict, repr=False)


class APIError(NinetwosError):
    """Base class for errors returned by, or while contacting, the API."""

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        type: str | None = None,
        param: str | None = None,
        status_code: int | None = None,
        request_id: str | None = None,
        retry_after: float | None = None,
        details: Mapping[str, Any] | None = None,
        body: Any = None,
        headers: Mapping[str, str] | None = None,
        operation: ResponseMeta | None = None,
        retryable: bool = False,
        ambiguous: bool = False,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.type = type
        self.param = param
        self.status_code = status_code
        self.request_id = request_id or (operation.request_id if operation else None)
        self.retry_after = retry_after
        self.details = dict(details) if isinstance(details, Mapping) else None
        self.body = body
        self.headers = dict(headers or {})
        self.operation = operation
        self.retryable = retryable
        self.ambiguous = ambiguous

    @property
    def operation_id(self) -> str | None:
        return self.operation.operation_id if self.operation else None

    @property
    def idempotency_key(self) -> str | None:
        return self.operation.idempotency_key if self.operation else None

    @property
    def detail(self) -> ErrorDetail:
        return ErrorDetail(
            message=self.message,
            code=self.code,
            type=self.type,
            param=self.param,
            status_code=self.status_code,
            request_id=self.request_id,
            retry_after=self.retry_after,
            details=self.details,
            body=self.body,
            headers=self.headers,
        )

    def __str__(self) -> str:
        parts = []
        if self.status_code is not None:
            parts.append(f"HTTP {self.status_code}")
        if self.code:
            parts.append(self.code)
        parts.append(self.message)
        if self.request_id:
            parts.append(f"request_id={self.request_id}")
        return " | ".join(parts)


class APIStatusError(APIError):
    """An HTTP response with a non-success status code."""


class APIConnectionError(APIError):
    """A transport failure before a usable HTTP response was received."""


class APITimeoutError(APIConnectionError):
    """A transport timeout. For POST this may be an ambiguous outcome."""


class APIResponseError(APIError):
    """The server returned a malformed or unexpected success response."""


class RequestValidationError(NinetwosError, ValueError):
    """Local validation of the qualified request contract failed."""

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.code = code


class BadRequestError(APIStatusError):
    pass


class AuthenticationError(APIStatusError):
    pass


class InsufficientFundsError(APIStatusError):
    pass


# Alias matching the HTTP status name.
PaymentRequiredError = InsufficientFundsError


class PermissionDeniedError(APIStatusError):
    pass


class NotFoundError(APIStatusError):
    pass


class ConflictError(APIStatusError):
    pass


class IdempotencyConflictError(ConflictError):
    """The same idempotency key was used with a different canonical payload.

    The SDK raises this locally when it can prove the mismatch, and maps a
    server conflict response to the same type when the server reports one.
    """

    def __init__(self, message: str, **kwargs: Any) -> None:
        kwargs.setdefault("code", "idempotency_conflict")
        kwargs.setdefault("status_code", 409)
        super().__init__(message, **kwargs)


class RequestInProgressError(ConflictError):
    """The server reports this idempotency key is already executing."""

    def __init__(self, message: str, **kwargs: Any) -> None:
        kwargs.setdefault("code", "execution_in_progress")
        kwargs.setdefault("status_code", 409)
        super().__init__(message, **kwargs)


class TerminalOutcomeError(ConflictError):
    """The execution reached a released/rejected terminal state.

    A same-key retry cannot resume it. A genuinely new logical request must
    use a new idempotency key.
    """

    def __init__(self, message: str, **kwargs: Any) -> None:
        kwargs.setdefault("code", "terminal_outcome")
        kwargs.setdefault("status_code", 409)
        super().__init__(message, **kwargs)


class RequestTooLargeError(APIStatusError):
    pass


class UnprocessableEntityError(APIStatusError):
    pass


class RateLimitError(APIStatusError):
    pass


class InternalServerError(APIStatusError):
    pass


class BadGatewayError(APIStatusError):
    pass


class ServiceUnavailableError(APIStatusError):
    pass


class InferenceUnavailableError(ServiceUnavailableError):
    """Definite pre-dispatch refusal; the reservation was released."""

    def __init__(self, message: str, **kwargs: Any) -> None:
        kwargs.setdefault("code", "inference_unavailable")
        kwargs.setdefault("status_code", 503)
        super().__init__(message, **kwargs)


class GatewayTimeoutError(APIStatusError):
    pass


class OutcomeUnknownError(APIError):
    """The request may have executed, but its outcome is not authoritative.

    This is the terminal recovery state. Callers must not blindly retry with a
    new idempotency key. They should inspect ``request_id`` with
    ``client.requests.retrieve()`` and reconcile usage/charges through the
    server-authoritative usage endpoint. A same-key replay may be safe only
    after the server reports a definitive state.
    """

    def __init__(
        self,
        message: str,
        *,
        operation: ResponseMeta | None = None,
        request_id: str | None = None,
        request_status: str | None = None,
        last_error: BaseException | None = None,
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("code", "inference_outcome_unknown")
        kwargs.setdefault("ambiguous", True)
        super().__init__(
            message,
            operation=operation,
            request_id=request_id,
            **kwargs,
        )
        self.request_status = request_status
        self.last_error = last_error


class StreamInterruptedError(NinetwosError):
    """An established SSE stream ended without a verified terminal marker.

    ``partial_content`` is transport evidence only. It is not billable usage
    and does not imply a server-side charge. The SDK never restarts a
    partially consumed stream automatically.
    """

    def __init__(
        self,
        message: str,
        *,
        operation: ResponseMeta | None = None,
        request_id: str | None = None,
        partial_content: str = "",
        chunk_count: int = 0,
        local_abort: bool = False,
        last_error: BaseException | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.operation = operation
        self.request_id = request_id or (operation.request_id if operation else None)
        self.partial_content = partial_content
        self.chunk_count = chunk_count
        self.local_abort = local_abort
        self.last_error = last_error

    @property
    def operation_id(self) -> str | None:
        return self.operation.operation_id if self.operation else None

    @property
    def idempotency_key(self) -> str | None:
        return self.operation.idempotency_key if self.operation else None

    def __str__(self) -> str:
        suffix = f" request_id={self.request_id}" if self.request_id else ""
        return f"{self.message}{suffix} (chunks={self.chunk_count})"


class StreamProtocolError(StreamInterruptedError):
    """The SSE stream contained malformed data or violated the wire contract."""


class UnexpectedResponseError(APIResponseError):
    """The response was successful HTTP but not the expected resource shape."""


_STATUS_ERRORS: dict[int, type[APIStatusError]] = {
    400: BadRequestError,
    401: AuthenticationError,
    402: InsufficientFundsError,
    403: PermissionDeniedError,
    404: NotFoundError,
    409: ConflictError,
    413: RequestTooLargeError,
    422: UnprocessableEntityError,
    429: RateLimitError,
    500: InternalServerError,
    502: BadGatewayError,
    503: ServiceUnavailableError,
    504: GatewayTimeoutError,
}

_CODE_ERRORS: dict[str, type[APIError]] = {
    "execution_in_progress": RequestInProgressError,
    "execution_already_processing": RequestInProgressError,
    "terminal_outcome": TerminalOutcomeError,
    "inference_unavailable": InferenceUnavailableError,
    "idempotency_conflict": IdempotencyConflictError,
    "idempotency_key_reuse": IdempotencyConflictError,
    "idempotency_key_reused": IdempotencyConflictError,
    "idempotency_mismatch": IdempotencyConflictError,
    "inference_outcome_unknown": OutcomeUnknownError,
}


def error_class_for(status_code: int | None, code: str | None) -> type[APIError]:
    if code and code in _CODE_ERRORS:
        return _CODE_ERRORS[code]
    if status_code is not None and status_code in _STATUS_ERRORS:
        return _STATUS_ERRORS[status_code]
    if status_code is not None and status_code >= 500:
        return InternalServerError
    return APIStatusError


def parse_error_body(
    body: Any,
) -> tuple[str, str | None, str | None, str | None, Mapping[str, Any] | None]:
    """Extract ``message/code/type/param/details`` from the coded envelope."""

    if isinstance(body, Mapping):
        error = body.get("error")
        if isinstance(error, Mapping):
            message = error.get("message")
            code = error.get("code")
            type_ = error.get("type")
            param = error.get("param")
            details = error.get("details")
            return (
                message if isinstance(message, str) and message else "The request could not be completed.",
                code if isinstance(code, str) else None,
                type_ if isinstance(type_, str) else None,
                param if isinstance(param, str) else None,
                details if isinstance(details, Mapping) else None,
            )
        if isinstance(error, str) and error:
            return error, None, None, None, None
        message = body.get("message")
        if isinstance(message, str) and message:
            return message, None, None, None, None
    if isinstance(body, str) and body.strip():
        return body.strip()[:1000], None, None, None, None
    return "The request could not be completed.", None, None, None, None


def build_api_error(
    *,
    status_code: int,
    body: Any,
    headers: Mapping[str, str],
    request_id: str | None,
    retry_after: float | None,
    operation: ResponseMeta | None = None,
    retryable: bool = False,
    ambiguous: bool = False,
) -> APIError:
    """Create the most specific normalized error for a response."""

    message, code, type_, param, details = parse_error_body(body)
    cls = error_class_for(status_code, code)
    kwargs: dict[str, Any] = {
        "code": code,
        "type": type_,
        "param": param,
        "status_code": status_code,
        "details": details,
        "request_id": request_id,
        "retry_after": retry_after,
        "body": body,
        "headers": headers,
        "operation": operation,
        "retryable": retryable,
        "ambiguous": ambiguous,
    }
    if cls is OutcomeUnknownError:
        return OutcomeUnknownError(
            message,
            operation=operation,
            request_id=request_id,
            request_status=None,
            status_code=status_code,
            retry_after=retry_after,
            details=details,
            body=body,
            headers=headers,
            retryable=False,
            ambiguous=True,
        )
    return cls(message, **kwargs)