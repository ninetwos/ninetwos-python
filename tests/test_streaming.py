from __future__ import annotations

import httpx
import pytest
from conftest import make_async_client
from mock_server import MockServer, SyncFaultStream

from ninetwos import (
    AsyncStream,
    ChatCompletionChunk,
    RequestValidationError,
    ResponseMeta,
    ServiceUnavailableError,
    Stream,
    StreamInterruptedError,
    StreamProtocolError,
)
from ninetwos._sse import SSEDecoder

MESSAGES = [{"role": "user", "content": "Hi"}]


def test_sse_decoder_handles_split_utf8_crlf_and_multiline():
    decoder = SSEDecoder()
    payload = "data: {\"text\": \"héllo\"}\r\ndata: second\r\n\r\n".encode()
    events = []
    for byte in payload:
        events.extend(decoder.feed(bytes([byte])))
    assert len(events) == 1
    assert events[0].data == '{"text": "héllo"}\nsecond'


def test_stream_yields_chunks_and_server_usage(client, server: MockServer):
    server.stream_text_parts = ["Hel", "lo"]
    stream = client.chat.completions.create(
        model="zuv-0.5",
        messages=MESSAGES,
        max_completion_tokens=16,
        stream=True,
        stream_options={"include_usage": True},
        idempotency_key="stream-key",
    )
    assert isinstance(stream, Stream)
    chunks = list(stream)

    assert [chunk.output_text for chunk in chunks] == ["Hel", "lo", "", ""]
    assert all(isinstance(chunk, ChatCompletionChunk) for chunk in chunks)
    assert stream.finished is True
    assert stream.saw_terminal_marker is True
    assert stream.partial_content == "Hello"
    assert stream.usage is not None
    assert stream.usage.prompt_tokens == 3
    assert stream.usage.completion_tokens == 2
    assert stream.usage.total_tokens == 5
    assert stream.request_id is not None
    assert server.executions == 1


def test_stream_without_usage_frame_does_not_fabricate_usage(client, server: MockServer):
    stream = client.chat.completions.create(
        model="zuv-0.5",
        messages=MESSAGES,
        max_completion_tokens=16,
        stream=True,
        stream_options={"include_usage": False},
        idempotency_key="no-usage-key",
    )
    list(stream)
    assert stream.usage is None


def test_stream_local_abort_does_not_call_cancel_endpoint(client, server: MockServer):
    stream = client.chat.completions.create(
        model="zuv-0.5",
        messages=MESSAGES,
        max_completion_tokens=16,
        stream=True,
        idempotency_key="abort-key",
    )
    first = next(stream)
    assert first.output_text == "Hello"
    stream.close()

    assert stream.local_abort is True
    assert stream.finished is True
    with pytest.raises(StopIteration):
        next(stream)
    # Local abort is not a server cancellation: no extra HTTP call is made.
    assert server.chat_posts == 1
    assert not any("cancel" in path for _, path in server.request_log)


def test_interrupted_stream_is_not_blindly_restarted(client, server: MockServer):
    server.stream_fault_after = 1
    stream = client.chat.completions.create(
        model="zuv-0.5",
        messages=MESSAGES,
        max_completion_tokens=16,
        stream=True,
        idempotency_key="interrupt-key",
    )
    iterator = iter(stream)
    assert next(iterator).output_text == "Hello"
    with pytest.raises(StreamInterruptedError) as caught:
        next(iterator)

    assert caught.value.partial_content == "Hello"
    assert caught.value.chunk_count == 1
    assert caught.value.local_abort is False
    assert caught.value.request_id == stream.request_id
    assert caught.value.idempotency_key == "interrupt-key"
    assert server.executions == 1
    assert server.chat_posts == 1


def test_stream_eof_without_done_marker_is_interrupted(client, server: MockServer):
    server.stream_omit_done = True
    stream = client.chat.completions.create(
        model="zuv-0.5",
        messages=MESSAGES,
        max_completion_tokens=16,
        stream=True,
        idempotency_key="eof-key",
    )
    with pytest.raises(StreamInterruptedError):
        list(stream)
    assert server.chat_posts == 1


def test_completed_stream_replay_returns_stored_completion_without_reexecution(
    client, server: MockServer
):
    first = client.chat.completions.create(
        model="zuv-0.5",
        messages=MESSAGES,
        max_completion_tokens=16,
        stream=True,
        idempotency_key="stream-replay-key",
    )
    list(first)
    assert first.request_id is not None

    second = client.chat.completions.create(
        model="zuv-0.5",
        messages=MESSAGES,
        max_completion_tokens=16,
        stream=True,
        idempotency_key="stream-replay-key",
    )
    assert isinstance(second, Stream)
    # The gateway replays a settled streaming request as a normal JSON
    # chat.completion, not as SSE. The SDK exposes it through the stream API.
    assert second.replay is True
    assert second.replayed_completion is not None
    assert second.replayed_completion.object == "chat.completion"
    assert second.replayed_completion.id == first.request_id
    assert second.operation.request_id == first.request_id
    assert second.operation.idempotency_key == "stream-replay-key"
    assert second.operation.operation_id == first.operation.operation_id
    assert second.operation.replayed is True

    chunks = list(second)
    assert len(chunks) == 1
    assert chunks[0].object == "chat.completion.chunk"
    assert chunks[0].output_text == "Hello"
    assert second.chunk_count == 1
    assert second.finished is True
    assert second.saw_terminal_marker is True
    assert second.usage is not None
    assert second.usage.prompt_tokens == 3
    assert second.usage.completion_tokens == 2
    assert second.usage.total_tokens == 5
    assert second.replayed_completion.usage is not None
    assert second.replayed_completion.usage.total_tokens == 5

    # Exactly one execution; the replay was served from stored JSON.
    assert server.executions == 1
    assert server.chat_posts == 2
    assert server.replays == 1
    assert server.replay_content_types[-1].startswith("application/json")
    assert "text/event-stream" not in server.replay_content_types[-1]


def test_interrupted_stream_replay_returns_stored_json_completion(
    client, server: MockServer
):
    server.stream_fault_after = 1
    first = client.chat.completions.create(
        model="zuv-0.5",
        messages=MESSAGES,
        max_completion_tokens=16,
        stream=True,
        idempotency_key="stream-recovery-key",
    )
    with pytest.raises(StreamInterruptedError):
        list(first)
    assert server.executions == 1
    assert server.chat_posts == 1

    # Simulate authoritative server-side reconciliation/settlement after the
    # interrupted stream. The client must not blindly restart; a same-key
    # retry retrieves the stored completion.
    record = next(
        record for record in server.records.values() if record.key == "stream-recovery-key"
    )
    record.state = "completed"

    replay = client.chat.completions.create(
        model="zuv-0.5",
        messages=MESSAGES,
        max_completion_tokens=16,
        stream=True,
        idempotency_key="stream-recovery-key",
    )
    assert isinstance(replay, Stream)
    assert replay.replay is True
    assert replay.replayed_completion is not None
    assert replay.replayed_completion.object == "chat.completion"
    assert replay.replayed_completion.id == record.request_id
    assert replay.operation.request_id == record.request_id
    assert replay.operation.idempotency_key == "stream-recovery-key"
    assert replay.operation.operation_id == first.operation.operation_id
    assert replay.operation.replayed is True

    chunks = list(replay)
    assert len(chunks) == 1
    assert chunks[0].output_text == "Hello"
    assert replay.usage is not None
    assert replay.usage.total_tokens == 5
    assert replay.finished is True
    assert replay.saw_terminal_marker is True

    # No second execution and no SSE requirement for the replay.
    assert server.executions == 1
    assert server.chat_posts == 2
    assert server.replays == 1
    assert server.replay_content_types[-1].startswith("application/json")
    assert "text/event-stream" not in server.replay_content_types[-1]


def test_malformed_sse_json_is_protocol_error():
    response = httpx.Response(
        200,
        headers={"Content-Type": "text/event-stream", "X-Request-Id": "req-1"},
        stream=SyncFaultStream([b"data: not-json\n\n"]),
    )
    meta = ResponseMeta(
        operation_id="op-1",
        idempotency_key="key-1",
        payload_sha256="digest",
        request_id="req-1",
        attempts=1,
    )
    stream = Stream(response, meta)
    with pytest.raises(StreamProtocolError):
        list(stream)


async def test_async_stream_and_interrupted_stream(server: MockServer):
    client = make_async_client(server)
    try:
        stream = await client.chat.completions.create(
            model="zuv-0.5",
            messages=MESSAGES,
            max_completion_tokens=16,
            stream=True,
            stream_options={"include_usage": True},
            idempotency_key="async-stream-key",
        )
        chunks = [chunk async for chunk in stream]
        assert "".join(chunk.output_text for chunk in chunks) == "Hello"
        assert stream.usage is not None
        assert stream.usage.total_tokens == 5

        server.stream_fault_after = 1
        interrupted = await client.chat.completions.create(
            model="zuv-0.5",
            messages=MESSAGES,
            max_completion_tokens=16,
            stream=True,
            idempotency_key="async-interrupt-key",
        )
        iterator = interrupted.__aiter__()
        assert (await iterator.__anext__()).output_text == "Hello"
        with pytest.raises(StreamInterruptedError):
            await iterator.__anext__()
        assert server.executions == 2
        assert server.chat_posts == 2
    finally:
        await client.aclose()

async def test_async_completed_stream_replay_uses_json_completion(server: MockServer):
    client = make_async_client(server)
    try:
        first = await client.chat.completions.create(
            model="zuv-0.5",
            messages=MESSAGES,
            max_completion_tokens=16,
            stream=True,
            idempotency_key="async-stream-replay-key",
        )
        _ = [chunk async for chunk in first]
        assert first.request_id is not None

        second = await client.chat.completions.create(
            model="zuv-0.5",
            messages=MESSAGES,
            max_completion_tokens=16,
            stream=True,
            idempotency_key="async-stream-replay-key",
        )
        assert isinstance(second, AsyncStream)
        assert second.replay is True
        assert second.replayed_completion is not None
        assert second.replayed_completion.id == first.request_id
        assert second.operation.request_id == first.request_id
        assert second.operation.operation_id == first.operation.operation_id
        assert second.operation.replayed is True

        chunks = [chunk async for chunk in second]
        assert len(chunks) == 1
        assert chunks[0].output_text == "Hello"
        assert second.usage is not None
        assert second.usage.total_tokens == 5
        assert second.finished is True
        assert second.saw_terminal_marker is True

        assert server.executions == 1
        assert server.chat_posts == 2
        assert server.replays == 1
        assert server.replay_content_types[-1].startswith("application/json")
        assert "text/event-stream" not in server.replay_content_types[-1]
    finally:
        await client.aclose()


def test_completed_stream_replay_during_serving_outage_creates_no_new_rows(
    client, server: MockServer
):
    first = client.chat.completions.create(
        model="zuv-0.5",
        messages=MESSAGES,
        max_completion_tokens=16,
        stream=True,
        idempotency_key="outage-replay-key",
    )
    list(first)
    assert server.new_financial_rows == 1
    assert server.new_metering_rows == 1

    server.serving_outage = True
    with pytest.raises(ServiceUnavailableError):
        client.models.list()

    replay = client.chat.completions.create(
        model="zuv-0.5",
        messages=MESSAGES,
        max_completion_tokens=16,
        stream=True,
        idempotency_key="outage-replay-key",
    )
    assert replay.replay is True
    assert replay.replayed_completion is not None
    assert replay.replayed_completion.id == first.request_id
    chunks = list(replay)
    assert len(chunks) == 1
    assert chunks[0].output_text == "Hello"
    assert replay.usage is not None
    assert replay.usage.total_tokens == 5

    # Durable replay creates no new execution, financial or metering rows.
    assert server.executions == 1
    assert server.replays == 1
    assert server.new_financial_rows == 1
    assert server.new_metering_rows == 1
    assert server.replay_content_types[-1].startswith("application/json")

    # New work remains subject to the outage.
    with pytest.raises(ServiceUnavailableError):
        client.chat.completions.create(
            model="zuv-0.5",
            messages=MESSAGES,
            max_completion_tokens=16,
            idempotency_key="new-work-during-outage",
        )
    assert server.new_financial_rows == 1
    assert server.new_metering_rows == 1


def test_invalid_stream_is_rejected_before_replay(client, server: MockServer):
    first = client.chat.completions.create(
        model="zuv-0.5",
        messages=MESSAGES,
        max_completion_tokens=16,
        stream=True,
        idempotency_key="strict-replay-key",
    )
    list(first)
    assert server.chat_posts == 1

    with pytest.raises(RequestValidationError) as caught:
        client.chat.completions.create(
            model="zuv-0.5",
            messages=MESSAGES,
            max_completion_tokens=16,
            stream="true",
            idempotency_key="strict-replay-key",
        )
    assert caught.value.code == "invalid_stream"
    # Structural validation happens before any replay/HTTP call.
    assert server.chat_posts == 1
    assert server.replays == 0
