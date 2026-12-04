"""SSE-backed streaming responses.

Streaming has stricter retry semantics than ordinary requests: once response
headers or bytes have been received, the SDK never restarts the operation.
``close()`` (or leaving a context manager) is a *local abort* only. There is
no public cancellation endpoint in the provisional contract; the server may
continue executing and may settle usage. Callers must use
``client.requests.retrieve(request_id)`` and ``client.usage.list()`` for the
authoritative server-side outcome.
"""

from __future__ import annotations

import json
import sys
from collections.abc import AsyncIterator, Iterator, Mapping
from types import TracebackType
from typing import Any

import httpx

if sys.version_info >= (3, 11):
    from typing import Self
else:  # pragma: no cover - exercised on Python 3.10
    from typing_extensions import Self

from ._errors import StreamInterruptedError, StreamProtocolError
from ._sse import ServerSentEvent, SSEDecoder
from ._types import (
    ChatCompletion,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionDelta,
    CompletionUsage,
    ResponseMeta,
)

_DONE = "[DONE]"


class _StreamState:
    def __init__(self, operation: ResponseMeta) -> None:
        self.operation = operation
        self.partial_content = ""
        self.chunk_count = 0
        self.usage: CompletionUsage | None = None
        self.finished = False
        self.saw_terminal_marker = False
        self.local_abort = False
        # True when the server returned a completed non-stream replay for a
        # request that originally asked for SSE. The completion is exposed
        # as a single synthetic chunk; no second execution occurred.
        self.replay = False
        self.replayed_completion: ChatCompletion | None = None

    @property
    def request_id(self) -> str | None:
        return self.operation.request_id

    def apply_event(self, event: ServerSentEvent) -> ChatCompletionChunk | None:
        data = event.data.strip()
        if data == _DONE:
            self.saw_terminal_marker = True
            self.finished = True
            return None
        if event.event == "error":
            raise StreamProtocolError(
                f"Server sent an SSE error event: {data[:500]}",
                operation=self.operation,
                request_id=self.request_id,
                partial_content=self.partial_content,
                chunk_count=self.chunk_count,
            )
        try:
            payload: Any = json.loads(data)
        except (ValueError, TypeError) as exc:
            raise StreamProtocolError(
                "Malformed JSON in SSE data frame.",
                operation=self.operation,
                request_id=self.request_id,
                partial_content=self.partial_content,
                chunk_count=self.chunk_count,
                last_error=exc,
            ) from exc
        if not isinstance(payload, Mapping):
            raise StreamProtocolError(
                "SSE data frame is not a JSON object.",
                operation=self.operation,
                request_id=self.request_id,
                partial_content=self.partial_content,
                chunk_count=self.chunk_count,
            )
        chunk = ChatCompletionChunk.from_dict(payload)
        self.chunk_count += 1
        if chunk.usage is not None:
            # Server-authoritative only. Never derive usage from text length.
            self.usage = chunk.usage
        for choice in chunk.choices:
            if choice.delta.content:
                self.partial_content += choice.delta.content
        return chunk

    def interrupted(self, message: str, cause: BaseException | None = None) -> StreamInterruptedError:
        return StreamInterruptedError(
            message,
            operation=self.operation,
            request_id=self.request_id,
            partial_content=self.partial_content,
            chunk_count=self.chunk_count,
            local_abort=self.local_abort,
            last_error=cause,
        )


class Stream(_StreamState):
    """Synchronous iterator over chat completion chunks."""

    def __init__(
        self,
        response: httpx.Response | None,
        operation: ResponseMeta,
        *,
        replay_completion: ChatCompletion | None = None,
    ) -> None:
        super().__init__(operation)
        self._response = response
        self.replayed_completion = replay_completion
        self.replay = replay_completion is not None
        self._decoder = SSEDecoder()
        self._events: list[ServerSentEvent] = []
        self._iterator = self._iterate_replay() if replay_completion is not None else self._iterate()

    @classmethod
    def from_completion(cls, completion: ChatCompletion, operation: ResponseMeta) -> Stream:
        """Expose a completed server replay without re-executing the request."""

        return cls(None, operation, replay_completion=completion)

    def _replay_chunk(self) -> ChatCompletionChunk:
        assert self.replayed_completion is not None
        completion = self.replayed_completion
        return ChatCompletionChunk(
            id=completion.id,
            object="chat.completion.chunk",
            created=completion.created,
            model=completion.model,
            choices=[
                ChatCompletionChunkChoice(
                    index=choice.index,
                    delta=ChatCompletionDelta(role=choice.message.role, content=choice.message.content),
                    finish_reason=choice.finish_reason,
                )
                for choice in completion.choices
            ],
            usage=completion.usage,
        )

    def _iterate_replay(self) -> Iterator[ChatCompletionChunk]:
        if self.local_abort:
            return
        chunk = self._replay_chunk()
        self.chunk_count = 1
        self.usage = chunk.usage
        self.partial_content = chunk.output_text
        self.saw_terminal_marker = True
        self.finished = True
        yield chunk

    def __iter__(self) -> Stream:
        return self

    def __next__(self) -> ChatCompletionChunk:
        try:
            return next(self._iterator)
        except StopIteration:
            raise
        except StreamInterruptedError:
            self.close()
            raise
        except Exception as exc:
            self.close()
            if self.local_abort:
                raise StopIteration from exc
            raise self.interrupted("The SSE stream was interrupted.", exc) from exc

    def _iterate(self) -> Iterator[ChatCompletionChunk]:
        try:
            for raw in self._response.iter_bytes():
                if self.local_abort:
                    return
                self._events.extend(self._decoder.feed(raw))
                while self._events:
                    if self.local_abort:
                        return
                    event = self._events.pop(0)
                    chunk = self.apply_event(event)
                    if chunk is not None:
                        yield chunk
                    if self.finished:
                        self.close()
                        return
            self._events.extend(self._decoder.close())
            while self._events:
                if self.local_abort:
                    return
                event = self._events.pop(0)
                chunk = self.apply_event(event)
                if chunk is not None:
                    yield chunk
                if self.finished:
                    self.close()
                    return
            if not self.saw_terminal_marker:
                raise self.interrupted("The SSE stream ended without a terminal [DONE] marker.")
        except StreamInterruptedError:
            raise
        except Exception as exc:
            if self.local_abort:
                return
            raise self.interrupted("The SSE stream was interrupted.", exc) from exc
        finally:
            if self.finished:
                self.close()

    def close(self) -> None:
        """Locally abort the HTTP stream. Does not cancel server execution."""

        if not self.finished:
            self.local_abort = True
        self.finished = True
        try:
            if self._response is not None:
                self._response.close()
        except Exception:  # noqa: BLE001, S110 - best-effort close
            pass

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class AsyncStream(_StreamState):
    """Asynchronous iterator over chat completion chunks."""

    def __init__(
        self,
        response: httpx.Response | None,
        operation: ResponseMeta,
        *,
        replay_completion: ChatCompletion | None = None,
    ) -> None:
        super().__init__(operation)
        self._response = response
        self.replayed_completion = replay_completion
        self.replay = replay_completion is not None
        self._decoder = SSEDecoder()
        self._events: list[ServerSentEvent] = []
        self._iterator = self._iterate_replay() if replay_completion is not None else self._iterate()

    @classmethod
    def from_completion(cls, completion: ChatCompletion, operation: ResponseMeta) -> AsyncStream:
        """Expose a completed server replay without re-executing the request."""

        return cls(None, operation, replay_completion=completion)

    def _replay_chunk(self) -> ChatCompletionChunk:
        assert self.replayed_completion is not None
        completion = self.replayed_completion
        return ChatCompletionChunk(
            id=completion.id,
            object="chat.completion.chunk",
            created=completion.created,
            model=completion.model,
            choices=[
                ChatCompletionChunkChoice(
                    index=choice.index,
                    delta=ChatCompletionDelta(role=choice.message.role, content=choice.message.content),
                    finish_reason=choice.finish_reason,
                )
                for choice in completion.choices
            ],
            usage=completion.usage,
        )

    async def _iterate_replay(self) -> AsyncIterator[ChatCompletionChunk]:
        if self.local_abort:
            return
        chunk = self._replay_chunk()
        self.chunk_count = 1
        self.usage = chunk.usage
        self.partial_content = chunk.output_text
        self.saw_terminal_marker = True
        self.finished = True
        yield chunk

    def __aiter__(self) -> AsyncStream:
        return self

    async def __anext__(self) -> ChatCompletionChunk:
        try:
            return await self._iterator.__anext__()
        except StopAsyncIteration:
            raise
        except StreamInterruptedError:
            await self.aclose()
            raise
        except Exception as exc:
            await self.aclose()
            if self.local_abort:
                raise StopAsyncIteration from exc
            raise self.interrupted("The SSE stream was interrupted.", exc) from exc

    async def _iterate(self) -> AsyncIterator[ChatCompletionChunk]:
        try:
            async for raw in self._response.aiter_bytes():
                if self.local_abort:
                    return
                self._events.extend(self._decoder.feed(raw))
                while self._events:
                    if self.local_abort:
                        return
                    event = self._events.pop(0)
                    chunk = self.apply_event(event)
                    if chunk is not None:
                        yield chunk
                    if self.finished:
                        await self.aclose()
                        return
            self._events.extend(self._decoder.close())
            while self._events:
                if self.local_abort:
                    return
                event = self._events.pop(0)
                chunk = self.apply_event(event)
                if chunk is not None:
                    yield chunk
                if self.finished:
                    await self.aclose()
                    return
            if not self.saw_terminal_marker:
                raise self.interrupted("The SSE stream ended without a terminal [DONE] marker.")
        except StreamInterruptedError:
            raise
        except Exception as exc:
            if self.local_abort:
                return
            raise self.interrupted("The SSE stream was interrupted.", exc) from exc
        finally:
            if self.finished:
                await self.aclose()

    async def aclose(self) -> None:
        """Locally abort the HTTP stream. Does not cancel server execution."""

        if not self.finished:
            self.local_abort = True
        self.finished = True
        try:
            if self._response is not None:
                await self._response.aclose()
        except Exception:  # noqa: BLE001, S110 - best-effort close
            pass

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.aclose()