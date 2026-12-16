"""Typed synchronous and asynchronous clients for the NineTwo's public API.

Resource interfaces are intentionally thin: canonicalization lives in
``_canonical`` and financial/retry semantics live in ``_transport``.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Literal, overload

import httpx

if sys.version_info >= (3, 11):
    from typing import Self
else:  # pragma: no cover - exercised on Python 3.10
    from typing_extensions import Self

from ._canonical import canonicalize_chat_request
from ._errors import NotFoundError
from ._retry import RetryPolicy
from ._streaming import AsyncStream, Stream
from ._transport import (
    DEFAULT_BASE_URL,
    AsyncTransport,
    SyncTransport,
    TransportConfig,
)
from ._types import ChatCompletion, Model, ModelList, ReasoningEffort, RequestState, ServiceStatus, UsageList


def _resolve_api_key(api_key: str | None) -> str | None:
    return api_key if api_key is not None else os.environ.get("NINETWOS_API_KEY")


def _resolve_base_url(base_url: str | None) -> str:
    return (
        base_url
        or os.environ.get("NINETWOS_BASE_URL")
        or os.environ.get("NINETWOS_URL")
        or DEFAULT_BASE_URL
    )


def _resolve_retry_policy(retry_policy: RetryPolicy | None, max_retries: int | None) -> RetryPolicy:
    if retry_policy is None:
        return RetryPolicy() if max_retries is None else RetryPolicy(max_retries=max_retries)
    if max_retries is not None:
        return replace(retry_policy, max_retries=max_retries)
    return retry_policy


class ModelsResource:
    """Dynamic model discovery and capability lookup."""

    def __init__(self, transport: SyncTransport) -> None:
        self._transport = transport

    def list(self, *, timeout: float | httpx.Timeout | None = None) -> ModelList:
        """List models visible to the authenticated key (possibly empty)."""

        return self._transport.models(timeout=timeout)

    def retrieve(
        self, model_id: str, *, timeout: float | httpx.Timeout | None = None
    ) -> Model:
        """Return one discoverable model by id.

        The public API has no single-model endpoint; this filters the
        authoritative ``GET /v1/models`` list client-side.
        """

        models = self.list(timeout=timeout)
        for model in models.data:
            if model.id == model_id:
                return model
        raise NotFoundError(
            f"Model {model_id!r} is not publicly discoverable for this key.",
            code="model_not_found",
            status_code=404,
        )


class AsyncModelsResource:
    """Async dynamic model discovery and capability lookup."""

    def __init__(self, transport: AsyncTransport) -> None:
        self._transport = transport

    async def list(self, *, timeout: float | httpx.Timeout | None = None) -> ModelList:
        return await self._transport.models(timeout=timeout)

    async def retrieve(
        self, model_id: str, *, timeout: float | httpx.Timeout | None = None
    ) -> Model:
        models = await self.list(timeout=timeout)
        for model in models.data:
            if model.id == model_id:
                return model
        raise NotFoundError(
            f"Model {model_id!r} is not publicly discoverable for this key.",
            code="model_not_found",
            status_code=404,
        )


class CompletionsResource:
    """Chat completions (OpenAI-compatible subset)."""

    def __init__(self, transport: SyncTransport) -> None:
        self._transport = transport

    @overload
    def create(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        model: str,
        max_completion_tokens: int | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        stop: list[str] | None = None,
        reasoning_effort: ReasoningEffort | None = None,
        context_profile: str | None = None,
        stream: Literal[False] = False,
        stream_options: dict[str, bool] | None = None,
        extra_body: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
        timeout: float | httpx.Timeout | None = None,
        max_retries: int | None = None,
    ) -> ChatCompletion: ...

    @overload
    def create(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        model: str,
        max_completion_tokens: int | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        stop: list[str] | None = None,
        reasoning_effort: ReasoningEffort | None = None,
        context_profile: str | None = None,
        stream: Literal[True],
        stream_options: dict[str, bool] | None = None,
        extra_body: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
        timeout: float | httpx.Timeout | None = None,
        max_retries: int | None = None,
    ) -> Stream: ...

    def create(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        model: str,
        max_completion_tokens: int | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        stop: list[str] | None = None,
        reasoning_effort: ReasoningEffort | None = None,
        context_profile: str | None = None,
        stream: bool = False,
        stream_options: dict[str, bool] | None = None,
        extra_body: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
        timeout: float | httpx.Timeout | None = None,
        max_retries: int | None = None,
    ) -> ChatCompletion | Stream:
        """Create one logical chat completion operation.

        The SDK generates one idempotency key and canonical payload for this
        call and reuses both across safe retries and ambiguous-outcome
        recovery. To manually replay the same logical operation, pass the
        same ``idempotency_key`` and identical parameters.
        """

        canonical = canonicalize_chat_request(
            model=model,
            messages=messages,
            max_completion_tokens=max_completion_tokens,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            reasoning_effort=reasoning_effort,
            context_profile=context_profile,
            stream=stream,
            stream_options=stream_options,
            extra_body=extra_body,
        )
        if canonical.payload["stream"]:
            return self._transport.chat_stream(
                canonical,
                idempotency_key,
                timeout=timeout,
                max_retries=max_retries,
            )
        return self._transport.chat_completion(
            canonical,
            idempotency_key,
            timeout=timeout,
            max_retries=max_retries,
        )


class AsyncCompletionsResource:
    """Async chat completions (OpenAI-compatible subset)."""

    def __init__(self, transport: AsyncTransport) -> None:
        self._transport = transport

    @overload
    async def create(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        model: str,
        max_completion_tokens: int | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        stop: list[str] | None = None,
        reasoning_effort: ReasoningEffort | None = None,
        context_profile: str | None = None,
        stream: Literal[False] = False,
        stream_options: dict[str, bool] | None = None,
        extra_body: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
        timeout: float | httpx.Timeout | None = None,
        max_retries: int | None = None,
    ) -> ChatCompletion: ...

    @overload
    async def create(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        model: str,
        max_completion_tokens: int | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        stop: list[str] | None = None,
        reasoning_effort: ReasoningEffort | None = None,
        context_profile: str | None = None,
        stream: Literal[True],
        stream_options: dict[str, bool] | None = None,
        extra_body: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
        timeout: float | httpx.Timeout | None = None,
        max_retries: int | None = None,
    ) -> AsyncStream: ...

    async def create(
        self,
        *,
        messages: Sequence[Mapping[str, Any]],
        model: str,
        max_completion_tokens: int | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        stop: list[str] | None = None,
        reasoning_effort: ReasoningEffort | None = None,
        context_profile: str | None = None,
        stream: bool = False,
        stream_options: dict[str, bool] | None = None,
        extra_body: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
        timeout: float | httpx.Timeout | None = None,
        max_retries: int | None = None,
    ) -> ChatCompletion | AsyncStream:
        canonical = canonicalize_chat_request(
            model=model,
            messages=messages,
            max_completion_tokens=max_completion_tokens,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            reasoning_effort=reasoning_effort,
            context_profile=context_profile,
            stream=stream,
            stream_options=stream_options,
            extra_body=extra_body,
        )
        if canonical.payload["stream"]:
            return await self._transport.chat_stream(
                canonical,
                idempotency_key,
                timeout=timeout,
                max_retries=max_retries,
            )
        return await self._transport.chat_completion(
            canonical,
            idempotency_key,
            timeout=timeout,
            max_retries=max_retries,
        )


class ChatResource:
    def __init__(self, transport: SyncTransport) -> None:
        self.completions = CompletionsResource(transport)


class AsyncChatResource:
    def __init__(self, transport: AsyncTransport) -> None:
        self.completions = AsyncCompletionsResource(transport)


class RequestsResource:
    """Server-authoritative request lookup."""

    def __init__(self, transport: SyncTransport) -> None:
        self._transport = transport

    def retrieve(self, request_id: str, *, timeout: float | httpx.Timeout | None = None) -> RequestState:
        return self._transport.request_state(request_id, timeout=timeout)


class AsyncRequestsResource:
    def __init__(self, transport: AsyncTransport) -> None:
        self._transport = transport

    async def retrieve(
        self, request_id: str, *, timeout: float | httpx.Timeout | None = None
    ) -> RequestState:
        return await self._transport.request_state(request_id, timeout=timeout)


class UsageResource:
    """Server-authoritative usage and charge history."""

    def __init__(self, transport: SyncTransport) -> None:
        self._transport = transport

    def list(
        self,
        *,
        from_date: str | None = None,
        to_date: str | None = None,
        key: str | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> UsageList:
        return self._transport.usage(
            from_date=from_date, to_date=to_date, key=key, timeout=timeout
        )


class AsyncUsageResource:
    def __init__(self, transport: AsyncTransport) -> None:
        self._transport = transport

    async def list(
        self,
        *,
        from_date: str | None = None,
        to_date: str | None = None,
        key: str | None = None,
        timeout: float | httpx.Timeout | None = None,
    ) -> UsageList:
        return await self._transport.usage(
            from_date=from_date, to_date=to_date, key=key, timeout=timeout
        )


class StatusResource:
    """Metered API-key/service diagnostic probe."""

    def __init__(self, transport: SyncTransport) -> None:
        self._transport = transport

    def retrieve(self, *, timeout: float | httpx.Timeout | None = None) -> ServiceStatus:
        return self._transport.status(timeout=timeout)


class AsyncStatusResource:
    def __init__(self, transport: AsyncTransport) -> None:
        self._transport = transport

    async def retrieve(
        self, *, timeout: float | httpx.Timeout | None = None
    ) -> ServiceStatus:
        return await self._transport.status(timeout=timeout)


class Ninetwos:
    """Synchronous NineTwo's client.

    ``api_key`` defaults to ``NINETWOS_API_KEY``. ``base_url`` defaults to
    ``NINETWOS_BASE_URL``, then ``NINETWOS_URL``, then the canonical public
    origin. Set it explicitly for staging/local development.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float | httpx.Timeout | None = None,
        max_retries: int | None = None,
        retry_policy: RetryPolicy | None = None,
        recovery_enabled: bool = True,
        recovery_timeout: float = 30.0,
        recovery_max_attempts: int = 4,
        recovery_poll_interval: float = 1.0,
        http_client: httpx.Client | None = None,
        default_headers: dict[str, str] | None = None,
    ) -> None:
        config = TransportConfig(
            api_key=_resolve_api_key(api_key),
            base_url=_resolve_base_url(base_url),
            timeout=timeout,
            retry_policy=_resolve_retry_policy(retry_policy, max_retries),
            recovery_enabled=recovery_enabled,
            recovery_timeout=recovery_timeout,
            recovery_max_attempts=recovery_max_attempts,
            recovery_poll_interval=recovery_poll_interval,
            default_headers=dict(default_headers or {}),
        )
        self._transport = SyncTransport(config, http_client=http_client)
        self.models = ModelsResource(self._transport)
        self.chat = ChatResource(self._transport)
        self.requests = RequestsResource(self._transport)
        self.usage = UsageResource(self._transport)
        self.status = StatusResource(self._transport)

    def close(self) -> None:
        self._transport.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


class AsyncNinetwos:
    """Asynchronous NineTwo's client (same contract as :class:`Ninetwos`)."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float | httpx.Timeout | None = None,
        max_retries: int | None = None,
        retry_policy: RetryPolicy | None = None,
        recovery_enabled: bool = True,
        recovery_timeout: float = 30.0,
        recovery_max_attempts: int = 4,
        recovery_poll_interval: float = 1.0,
        http_client: httpx.AsyncClient | None = None,
        default_headers: dict[str, str] | None = None,
    ) -> None:
        config = TransportConfig(
            api_key=_resolve_api_key(api_key),
            base_url=_resolve_base_url(base_url),
            timeout=timeout,
            retry_policy=_resolve_retry_policy(retry_policy, max_retries),
            recovery_enabled=recovery_enabled,
            recovery_timeout=recovery_timeout,
            recovery_max_attempts=recovery_max_attempts,
            recovery_poll_interval=recovery_poll_interval,
            default_headers=dict(default_headers or {}),
        )
        self._transport = AsyncTransport(config, http_client=http_client)
        self.models = AsyncModelsResource(self._transport)
        self.chat = AsyncChatResource(self._transport)
        self.requests = AsyncRequestsResource(self._transport)
        self.usage = AsyncUsageResource(self._transport)
        self.status = AsyncStatusResource(self._transport)

    async def aclose(self) -> None:
        await self._transport.aclose()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.aclose()