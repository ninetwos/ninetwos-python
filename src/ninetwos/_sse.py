"""Incremental Server-Sent Events decoder (SSE / text/event-stream).

The decoder is transport agnostic and handles split UTF-8 sequences, CRLF,
comments/heartbeats, multi-line ``data:`` fields and the ``[DONE]`` marker.
It never interprets payloads; JSON validation belongs to the stream layer so
malformed frames can be surfaced as protocol errors instead of silently
dropped (the gateway's own internal adapter is deliberately more lenient).
"""

from __future__ import annotations

import codecs
from dataclasses import dataclass


@dataclass(frozen=True)
class ServerSentEvent:
    data: str
    event: str | None = None
    id: str | None = None
    retry: int | None = None


class SSEDecoder:
    def __init__(self) -> None:
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
        self._buffer = ""
        self._data_lines: list[str] = []
        self._event: str | None = None
        self._id: str | None = None
        self._retry: int | None = None

    def feed(self, chunk: bytes) -> list[ServerSentEvent]:
        self._buffer += self._decoder.decode(chunk, final=False)
        events: list[ServerSentEvent] = []
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            line = line.removesuffix("\r")
            event = self._consume_line(line)
            if event is not None:
                events.append(event)
        return events

    def close(self) -> list[ServerSentEvent]:
        """Flush the decoder. Returns any complete events left in the buffer."""

        self._buffer += self._decoder.decode(b"", final=True)
        events: list[ServerSentEvent] = []
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            line = line.removesuffix("\r")
            event = self._consume_line(line)
            if event is not None:
                events.append(event)
        return events

    @property
    def pending(self) -> bool:
        """True when an incomplete event or line remains at EOF."""

        return bool(self._buffer or self._data_lines or self._event or self._id or self._retry)

    def _consume_line(self, line: str) -> ServerSentEvent | None:
        if line == "":
            return self._dispatch()
        if line.startswith(":"):
            return None
        if ":" in line:
            field, value = line.split(":", 1)
            value = value.removeprefix(" ")
        else:
            field, value = line, ""
        if field == "data":
            self._data_lines.append(value)
        elif field == "event":
            self._event = value
        elif field == "id" and "\x00" not in value:
            self._id = value
        elif field == "retry":
            try:
                self._retry = int(value)
            except ValueError:
                pass
        return None

    def _dispatch(self) -> ServerSentEvent | None:
        if not self._data_lines:
            self._event = None
            self._retry = None
            return None
        event = ServerSentEvent(
            data="\n".join(self._data_lines),
            event=self._event,
            id=self._id,
            retry=self._retry,
        )
        self._data_lines = []
        self._event = None
        self._retry = None
        return event