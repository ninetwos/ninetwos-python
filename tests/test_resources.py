from __future__ import annotations

import pytest
from conftest import make_async_client, make_sync_client
from mock_server import MockServer

from ninetwos import (
    AuthenticationError,
    ChatCompletion,
    InsufficientFundsError,
    ModelList,
    RequestState,
    UsageList,
)


def test_models_list_typed_and_priced(client, server: MockServer):
    result = client.models.list()
    assert isinstance(result, ModelList)
    assert result.object == "list"
    assert result.data[0].id == "zuv-0.5"
    assert result.data[0].pricing is not None
    assert result.data[0].pricing.input_per_million_tokens == "$1.25"


def test_chat_completion_exposes_one_logical_identity(client, server: MockServer):
    result = client.chat.completions.create(
        model="zuv-0.5",
        messages=[{"role": "user", "content": "Hi"}],
        max_completion_tokens=16,
        idempotency_key="logical-key-1",
    )
    assert isinstance(result, ChatCompletion)
    assert result.output_text == "Hello"
    assert result.request_id == result.id
    assert result.meta is not None
    assert result.meta.idempotency_key == "logical-key-1"
    assert result.meta.operation_id
    assert result.meta.attempts == 1
    assert result.meta.payload_sha256
    assert server.operation_ids_seen == [result.meta.operation_id]


def test_usage_and_charges_are_server_authoritative(client, server: MockServer):
    server.response_text = "x" * 1000
    server.prompt_tokens = 999
    server.completion_tokens = 2
    result = client.chat.completions.create(
        model="zuv-0.5",
        messages=[{"role": "user", "content": "Hi"}],
        max_completion_tokens=16,
    )
    assert result.usage is not None
    assert result.usage.prompt_tokens == 999
    assert result.usage.completion_tokens == 2
    assert result.usage.total_tokens == 1001
    # No local token estimation or charge calculation.
    assert result.usage.total_tokens != len(result.output_text)


def test_request_lookup_and_usage_lookup(client, server: MockServer):
    created = client.chat.completions.create(
        model="zuv-0.5",
        messages=[{"role": "user", "content": "Hi"}],
        max_completion_tokens=16,
    )
    state = client.requests.retrieve(created.id)
    assert isinstance(state, RequestState)
    assert state.status == "completed"
    assert state.input_tokens == 3
    assert state.output_tokens == 2

    usage = client.usage.list(from_date="2026-01-01", to_date="2026-01-02", key="key-uuid")
    assert isinstance(usage, UsageList)
    assert usage.summary.requests == 1
    assert usage.data[0].usage.total_tokens == 5
    assert usage.data[0].price is not None
    assert usage.data[0].price.input_per_million_tokens == "$1.25"
    assert server.last_query == {
        "from": ["2026-01-01"],
        "to": ["2026-01-02"],
        "key": ["key-uuid"],
    }


def test_error_normalization_and_no_retry_on_auth_failure(client, server: MockServer):
    server.http_error_sequence.append(
        (401, {"error": {"code": "invalid_key", "message": "Invalid API key."}}, {})
    )
    with pytest.raises(AuthenticationError) as caught:
        client.models.list()
    assert caught.value.code == "invalid_key"
    assert caught.value.status_code == 401
    assert caught.value.retryable is False
    assert server.attempts == 1


def test_insufficient_funds_is_not_retried(client, server: MockServer):
    server.http_error_sequence.append(
        (402, {"error": {"code": "insufficient_funds", "message": "Insufficient funds."}}, {})
    )
    with pytest.raises(InsufficientFundsError) as caught:
        client.chat.completions.create(
            model="zuv-0.5",
            messages=[{"role": "user", "content": "Hi"}],
            max_completion_tokens=16,
        )
    assert caught.value.code == "insufficient_funds"
    assert server.chat_posts == 1


async def test_async_models_and_chat(server: MockServer):
    client = make_async_client(server)
    try:
        models = await client.models.list()
        assert models.data[0].id == "zuv-0.5"
        result = await client.chat.completions.create(
            model="zuv-0.5",
            messages=[{"role": "user", "content": "Hi"}],
            max_completion_tokens=16,
        )
        assert result.output_text == "Hello"
        assert result.request_id == result.id
    finally:
        await client.aclose()


def test_sync_client_context_manager(server: MockServer):
    with make_sync_client(server) as client:
        assert client.models.list().data[0].id == "zuv-0.5"