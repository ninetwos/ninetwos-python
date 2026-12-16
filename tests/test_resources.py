from __future__ import annotations

import json

import pytest
from conftest import make_async_client, make_sync_client
from mock_server import MockServer

from ninetwos import (
    AuthenticationError,
    ChatCompletion,
    InsufficientFundsError,
    ModelList,
    NotFoundError,
    RequestState,
    ServiceStatus,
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

def test_dynamic_model_capabilities_and_lookup(client, server: MockServer):
    model = client.models.list().data[0]
    assert model.capabilities is not None
    assert model.capabilities.version == "1"
    assert model.capabilities.limits.context_window.profile == 32768
    assert model.capabilities.limits.context_window.serving == 98304
    assert model.capabilities.limits.context_window.effective == 32768
    assert model.capabilities.limits.max_output_tokens.profile == 4096
    assert model.capabilities.limits.max_output_tokens.serving == 8192
    assert model.capabilities.limits.max_output_tokens.effective == 4096
    assert model.recommended_max_completion_tokens == 4096
    assert model.effective_context_window == 32768
    assert model.supports_streaming is True
    assert model.capabilities.features.cancellation is True
    assert model.capabilities.features.execution_lookup is True
    assert model.capabilities.features.tool_calls is False
    assert model.capabilities.features.reasoning_effort is None

    assert client.models.retrieve("zuv-0.5").id == "zuv-0.5"
    with pytest.raises(NotFoundError):
        client.models.retrieve("not-discoverable")


def test_status_resource(client):
    status = client.status.retrieve()
    assert isinstance(status, ServiceStatus)
    assert status.service == "ninetwos-platform"
    assert status.status == "ok"


def test_reasoning_content_is_passthrough_not_output_text(client, server: MockServer):
    server.reasoning_content = "Thinking…"
    result = client.chat.completions.create(
        model="zuv-0.5",
        messages=[{"role": "user", "content": "Hi"}],
        max_completion_tokens=16,
    )
    assert result.choices[0].message.reasoning_content == "Thinking…"
    assert result.output_text == "Hello"

    server.stream_text_parts = ["Hello"]
    stream = client.chat.completions.create(
        model="zuv-0.5",
        messages=[{"role": "user", "content": "Hi"}],
        max_completion_tokens=16,
        stream=True,
        idempotency_key="reasoning-stream",
    )
    chunks = list(stream)
    assert chunks[0].choices[0].delta.reasoning_content == "Thinking…"
    assert stream.partial_content == "Hello"


async def test_async_status_resource(server: MockServer):
    client = make_async_client(server)
    try:
        status = await client.status.retrieve()
        assert status.status == "ok"
    finally:
        await client.aclose()


def test_model_context_profiles_and_default_reasoning(client):
    model = client.models.list().data[0]
    assert [profile.id for profile in model.context_profiles] == ["standard", "extended"]
    assert [profile.context_window for profile in model.context_profiles] == [262144, 1048576]
    assert model.context_profiles[0].default is True
    assert model.reasoning_efforts == ("low", "medium", "high")
    assert model.default_reasoning_effort == "medium"


def test_chat_completion_sends_context_profile_and_medium_reasoning(client, server):
    result = client.chat.completions.create(
        model="zuv-1",
        messages=[{"role": "user", "content": "Hi"}],
        max_completion_tokens=16,
        context_profile="extended",
        reasoning_effort="medium",
        idempotency_key="context-medium",
    )
    assert result.output_text == "Hello"
    payload = json.loads(server.payloads_seen[-1])
    assert payload["model"] == "zuv-1"
    assert payload["context_profile"] == "extended"
    assert payload["reasoning_effort"] == "medium"
