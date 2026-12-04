from __future__ import annotations

import asyncio

import pytest
from conftest import make_async_client
from mock_server import MockServer

from ninetwos import (
    IdempotencyConflictError,
    OutcomeUnknownError,
    RequestInProgressError,
)

MESSAGES = [{"role": "user", "content": "Hi"}]


async def create(client, **overrides):
    kwargs = {
        "model": "zuv-0.5",
        "messages": MESSAGES,
        "max_completion_tokens": 16,
        "idempotency_key": "async-key",
    }
    kwargs.update(overrides)
    return await client.chat.completions.create(**kwargs)


async def test_async_connection_retry_preserves_operation(server: MockServer):
    client = make_async_client(server)
    try:
        server.connect_failures = 2
        result = await create(client, idempotency_key="async-connect")

        assert result.output_text == "Hello"
        assert server.executions == 1
        assert server.attempts == 3
        assert len(set(server.idempotency_keys_seen)) == 1
        assert len(set(server.payloads_seen)) == 1
        assert len(set(server.operation_ids_seen)) == 1
        assert result.meta is not None and result.meta.attempts == 3
    finally:
        await client.aclose()


async def test_async_ambiguous_recovery_replays_once(server: MockServer):
    client = make_async_client(server)
    try:
        server.drop_after_dispatch = 1
        result = await create(client, idempotency_key="async-ambiguous")

        assert result.output_text == "Hello"
        assert server.executions == 1
        assert server.chat_posts == 2
        assert result.meta is not None and result.meta.replayed is True
    finally:
        await client.aclose()


async def test_async_concurrent_duplicate_coalesces(server: MockServer):
    server.async_response_delay = 0.2
    client = make_async_client(server)
    try:
        first, second = await asyncio.gather(
            create(client, idempotency_key="async-concurrent"),
            create(client, idempotency_key="async-concurrent"),
        )
        assert first.id == second.id
        assert first.meta is not None and second.meta is not None
        assert first.meta.operation_id == second.meta.operation_id
        assert server.executions == 1
        assert server.chat_posts == 1
    finally:
        await client.aclose()


async def test_async_cross_client_duplicate_is_in_progress(server: MockServer):
    server.async_response_delay = 0.4
    first_client = make_async_client(server)
    second_client = make_async_client(server)
    try:
        pending = asyncio.create_task(create(first_client, idempotency_key="async-cross"))
        deadline = asyncio.get_running_loop().time() + 2
        while server.chat_posts < 1 and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.005)
        with pytest.raises(RequestInProgressError):
            await create(second_client, idempotency_key="async-cross")
        await pending
        replay = await create(second_client, idempotency_key="async-cross")
        assert replay.id == pending.result().id
        assert server.executions == 1
    finally:
        await first_client.aclose()
        await second_client.aclose()


async def test_async_unresolved_outcome(server: MockServer):
    client = make_async_client(server)
    try:
        server.drop_after_dispatch = 1
        server.state_after_drop = "requires_review"
        with pytest.raises(OutcomeUnknownError) as caught:
            await create(client, idempotency_key="async-review")
        assert caught.value.request_status == "requires_review"
        assert caught.value.request_id is not None
        assert server.executions == 1
    finally:
        await client.aclose()


async def test_async_same_key_conflict(server: MockServer):
    first_client = make_async_client(server)
    second_client = make_async_client(server)
    try:
        await create(first_client, idempotency_key="async-conflict", messages=[{"role": "user", "content": "A"}])
        with pytest.raises(IdempotencyConflictError):
            await create(
                second_client,
                idempotency_key="async-conflict",
                messages=[{"role": "user", "content": "B"}],
            )
        assert server.executions == 1
        assert server.chat_posts == 2
    finally:
        await first_client.aclose()
        await second_client.aclose()