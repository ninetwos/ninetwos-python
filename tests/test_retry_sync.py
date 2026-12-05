from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from conftest import make_sync_client
from mock_server import MockServer

from ninetwos import (
    BadRequestError,
    IdempotencyConflictError,
    InferenceUnavailableError,
    OutcomeUnknownError,
    RateLimitError,
    RequestInProgressError,
    ServiceUnavailableError,
    TerminalOutcomeError,
)

MESSAGES = [{"role": "user", "content": "Hi"}]


def create(client, **overrides):
    kwargs = {
        "model": "zuv-0.5",
        "messages": MESSAGES,
        "max_completion_tokens": 16,
        "idempotency_key": "logical-key",
    }
    kwargs.update(overrides)
    return client.chat.completions.create(**kwargs)


def test_connection_before_dispatch_retries_same_operation(client, server: MockServer):
    server.connect_failures = 2
    result = create(client, idempotency_key="connect-key")

    assert result.output_text == "Hello"
    assert server.executions == 1
    assert server.attempts == 3
    assert server.chat_posts == 1
    # Every attempt, including the ones that never reached the application,
    # carried the same key, exact bytes and caller-visible operation id.
    assert len(server.idempotency_keys_seen) == 3
    assert set(server.idempotency_keys_seen) == {"connect-key"}
    assert len(set(server.payloads_seen)) == 1
    assert len(set(server.operation_ids_seen)) == 1
    assert result.meta is not None
    assert result.meta.attempts == 3
    assert result.meta.operation_id == server.operation_ids_seen[0]


def test_ambiguous_after_dispatch_recovers_by_replay_without_reexecution(
    client, server: MockServer
):
    server.drop_after_dispatch = 1  # response lost after the server executed
    result = create(client, idempotency_key="ambiguous-key")

    assert result.output_text == "Hello"
    assert server.executions == 1
    assert server.chat_posts == 2
    assert server.replays == 1
    assert result.meta is not None
    assert result.meta.replayed is True
    assert result.meta.attempts == 2


def test_unknown_503_after_dispatch_uses_status_then_replay(client, server: MockServer):
    server.unknown_after_dispatch = 1
    result = create(client, idempotency_key="unknown-key")

    assert result.output_text == "Hello"
    assert server.executions == 1
    assert server.chat_posts == 2
    assert ("GET", f"/v1/requests/{result.id}") in server.request_log


def test_unknown_503_without_request_id_still_replays_same_key(client, server: MockServer):
    server.unknown_after_dispatch = 1
    server.unknown_includes_request_id = False
    result = create(client, idempotency_key="unknown-no-id")

    assert result.output_text == "Hello"
    assert server.executions == 1
    assert server.chat_posts == 2


def test_in_progress_replay_waits_then_returns_stored_result(client, server: MockServer):
    server.drop_after_dispatch = 1
    server.state_after_drop = "in_progress"
    server.replays_before_complete = 1

    result = create(client, idempotency_key="in-progress-key")

    assert result.output_text == "Hello"
    assert server.executions == 1
    assert server.chat_posts == 3  # original, 409 replay, completed replay
    assert result.meta is not None
    assert result.meta.attempts == 3


def test_manual_replay_returns_same_response_without_second_execution(
    client, server: MockServer
):
    first = create(client, idempotency_key="replay-key")
    second = create(client, idempotency_key="replay-key")

    assert first.id == second.id
    assert server.executions == 1
    assert server.chat_posts == 2
    assert server.replays == 1
    assert second.meta is not None
    assert second.meta.replayed is True
    assert first.meta is not None
    assert second.meta.operation_id == first.meta.operation_id


def test_same_key_different_payload_is_local_conflict(client, server: MockServer):
    create(client, idempotency_key="conflict-key", messages=[{"role": "user", "content": "A"}])

    with pytest.raises(IdempotencyConflictError) as caught:
        create(client, idempotency_key="conflict-key", messages=[{"role": "user", "content": "B"}])

    assert caught.value.status_code == 409
    assert caught.value.idempotency_key == "conflict-key"
    assert server.executions == 1
    assert server.chat_posts == 1
    assert server.attempts == 1


def test_same_key_different_payload_is_server_conflict_for_fresh_client(
    server: MockServer,
):
    first_client = make_sync_client(server)
    second_client = make_sync_client(server)
    create(first_client, idempotency_key="shared-key", messages=[{"role": "user", "content": "A"}])

    with pytest.raises(IdempotencyConflictError) as caught:
        create(second_client, idempotency_key="shared-key", messages=[{"role": "user", "content": "B"}])

    assert caught.value.status_code == 409
    assert server.executions == 1
    assert server.chat_posts == 2


def test_concurrent_duplicate_calls_coalesce_to_one_execution(server: MockServer):
    server.response_delay = 0.2
    client = make_sync_client(server)
    barrier = threading.Barrier(2)

    def worker():
        barrier.wait()
        return create(client, idempotency_key="concurrent-key")

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(worker)
        second = pool.submit(worker)
        result_a = first.result(timeout=5)
        result_b = second.result(timeout=5)

    assert result_a.id == result_b.id
    assert result_a.meta is not None and result_b.meta is not None
    assert result_a.meta.operation_id == result_b.meta.operation_id
    assert result_a.meta.attempts == 1
    assert server.executions == 1
    assert server.chat_posts == 1


def test_concurrent_duplicate_from_separate_client_gets_in_progress(server: MockServer):
    server.response_delay = 0.4
    first_client = make_sync_client(server)
    second_client = make_sync_client(server)

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(create, first_client, idempotency_key="cross-client-key")
        deadline = time.time() + 2
        while server.chat_posts < 1 and time.time() < deadline:
            time.sleep(0.005)
        with pytest.raises(RequestInProgressError) as caught:
            create(second_client, idempotency_key="cross-client-key")
        assert caught.value.request_id is not None
        first = pending.result(timeout=5)

    # A later same-key retry is a replay, not a second execution.
    replayed = create(second_client, idempotency_key="cross-client-key")
    assert replayed.id == first.id
    assert server.executions == 1


def test_rate_limit_is_retried_with_same_operation(client, server: MockServer):
    server.http_error_sequence.extend(
        [
            (429, {"error": {"code": "rate_limit_exceeded", "message": "Slow down."}}, {"Retry-After": "0"}),
            (429, {"error": {"code": "rate_limit_exceeded", "message": "Slow down."}}, {"Retry-After": "0"}),
        ]
    )
    result = create(client, idempotency_key="rate-key")

    assert result.output_text == "Hello"
    assert server.executions == 1
    assert server.chat_posts == 3
    assert len(set(server.idempotency_keys_seen)) == 1
    assert len(set(server.payloads_seen)) == 1
    assert len(set(server.operation_ids_seen)) == 1
    assert result.meta is not None and result.meta.attempts == 3


def test_pre_dispatch_503_is_retried(client, server: MockServer):
    server.http_error_sequence.append(
        (503, {"error": {"code": "model_unavailable", "message": "Not ready."}}, {})
    )
    result = create(client, idempotency_key="pre-dispatch-key")

    assert result.output_text == "Hello"
    assert server.executions == 1
    assert server.chat_posts == 2


def test_validation_error_is_not_retried(client, server: MockServer):
    server.http_error_sequence.append(
        (400, {"error": {"code": "invalid_request", "message": "Bad."}}, {})
    )
    with pytest.raises(BadRequestError):
        create(client, idempotency_key="bad-key")

    assert server.chat_posts == 1
    assert server.executions == 0


def test_unresolved_recovery_surfaces_requires_review(client, server: MockServer):
    server.drop_after_dispatch = 1
    server.state_after_drop = "requires_review"

    with pytest.raises(OutcomeUnknownError) as caught:
        create(client, idempotency_key="review-key")

    assert caught.value.request_id is not None
    assert caught.value.request_status == "requires_review"
    assert caught.value.ambiguous is True
    assert caught.value.idempotency_key == "review-key"
    assert server.executions == 1
    assert server.chat_posts == 2  # original + one replay that reported in-progress


def test_unresolved_recovery_budget_exhaustion(client, server: MockServer):
    server.drop_after_dispatch = 1
    server.state_after_drop = "in_progress"
    server.replays_before_complete = 0
    client = make_sync_client(
        server,
        recovery_max_attempts=2,
        recovery_timeout=10.0,
        recovery_poll_interval=0.0,
    )

    with pytest.raises(OutcomeUnknownError) as caught:
        create(client, idempotency_key="budget-key")

    assert caught.value.request_status == "processing"
    assert caught.value.request_id is not None
    assert server.executions == 1
    assert server.chat_posts == 3  # original + two bounded replays


def test_ambiguous_outcome_with_recovery_disabled_is_terminal(server: MockServer):
    server.drop_after_dispatch = 1
    client = make_sync_client(server, recovery_enabled=False)

    with pytest.raises(OutcomeUnknownError) as caught:
        create(client, idempotency_key="no-recovery-key")

    assert caught.value.request_id is None
    assert caught.value.ambiguous is True
    assert server.executions == 1
    assert server.chat_posts == 1


def test_unknown_503_with_recovery_disabled_is_terminal(server: MockServer):
    server.unknown_after_dispatch = 1
    client = make_sync_client(server, recovery_enabled=False)

    with pytest.raises(OutcomeUnknownError) as caught:
        create(client, idempotency_key="no-recovery-503")

    assert caught.value.request_id is not None
    assert server.executions == 1
    assert server.chat_posts == 1


def test_stream_ambiguous_before_headers_is_not_restarted(client, server: MockServer):
    server.drop_after_dispatch = 1

    with pytest.raises(OutcomeUnknownError):
        client.chat.completions.create(
            model="zuv-0.5",
            messages=MESSAGES,
            max_completion_tokens=16,
            stream=True,
            idempotency_key="stream-preheader-key",
        )

    assert server.executions == 1
    assert server.chat_posts == 1


def test_terminal_failed_status_is_not_replayed(client, server: MockServer):
    server.drop_after_dispatch = 1
    server.state_after_drop = "failed"

    with pytest.raises(ServiceUnavailableError) as caught:
        create(client, idempotency_key="failed-key")

    assert caught.value.code == "execution_failed"
    assert server.executions == 1
    assert server.chat_posts == 2

def test_idempotency_conflict_is_never_retried(client, server: MockServer):
    server.http_error_sequence.append(
        (
            409,
            {
                "error": {
                    "code": "idempotency_conflict",
                    "message": "This Idempotency-Key was already used with a different request payload.",
                }
            },
            {},
        )
    )
    with pytest.raises(IdempotencyConflictError) as caught:
        create(client, idempotency_key="conflict-no-retry")

    assert caught.value.code == "idempotency_conflict"
    assert server.chat_posts == 1
    assert server.executions == 0


@pytest.mark.parametrize("code", ["execution_in_progress", "execution_already_processing"])
def test_in_progress_409_is_retried_with_same_key_and_payload(
    client, server: MockServer, code: str
):
    server.http_error_sequence.append(
        (
            409,
            {"error": {"code": code, "message": "In progress."}},
            {"X-Request-Id": "req-in-progress"},
        )
    )
    result = create(client, idempotency_key=f"{code}-key")

    assert result.output_text == "Hello"
    assert server.chat_posts == 2
    assert server.executions == 1
    assert set(server.idempotency_keys_seen) == {f"{code}-key"}
    assert len(set(server.payloads_seen)) == 1


def test_in_progress_409_exposes_request_id_when_retries_exhausted(server: MockServer):
    client = make_sync_client(server, max_retries=0)
    server.http_error_sequence.append(
        (
            409,
            {"error": {"code": "execution_in_progress", "message": "In progress."}},
            {"X-Request-Id": "req-in-progress"},
        )
    )
    with pytest.raises(RequestInProgressError) as caught:
        create(client, idempotency_key="in-progress-no-retry")

    assert caught.value.request_id == "req-in-progress"
    assert server.chat_posts == 1


def test_terminal_outcome_is_not_retried(client, server: MockServer):
    server.http_error_sequence.append(
        (
            409,
            {
                "error": {
                    "code": "terminal_outcome",
                    "message": "This execution has reached a terminal outcome.",
                }
            },
            {},
        )
    )
    with pytest.raises(TerminalOutcomeError) as caught:
        create(client, idempotency_key="terminal-key")

    assert caught.value.code == "terminal_outcome"
    assert server.chat_posts == 1


def test_inference_unavailable_is_not_retried(client, server: MockServer):
    server.http_error_sequence.append(
        (
            503,
            {
                "error": {
                    "code": "inference_unavailable",
                    "message": "Inference backend is temporarily unavailable.",
                }
            },
            {"X-Request-Id": "req-refused"},
        )
    )
    with pytest.raises(InferenceUnavailableError) as caught:
        create(client, idempotency_key="refused-key")

    assert caught.value.code == "inference_unavailable"
    assert caught.value.request_id == "req-refused"
    assert server.chat_posts == 1


def test_post_reservation_concurrency_error_carries_request_id(server: MockServer):
    client = make_sync_client(server, max_retries=0)
    server.http_error_sequence.append(
        (
            429,
            {"error": {"code": "concurrency_limit", "message": "Too many concurrent requests."}},
            {"X-Request-Id": "req-concurrency"},
        )
    )
    with pytest.raises(RateLimitError) as caught:
        create(client, idempotency_key="concurrency-key")

    assert caught.value.request_id == "req-concurrency"
    assert server.chat_posts == 1


def test_terminal_outcome_during_recovery_is_not_replayed(client, server: MockServer):
    server.drop_after_dispatch = 1
    server.state_after_drop = "released"

    with pytest.raises(TerminalOutcomeError) as caught:
        create(client, idempotency_key="terminal-recovery-key")

    assert caught.value.code == "terminal_outcome"
    assert server.executions == 1
    assert server.chat_posts == 2  # original + one replay that reported terminal


@pytest.mark.parametrize("code", ["invalid_request", "invalid_stream"])
def test_structural_validation_errors_are_coded_bad_requests(
    client, server: MockServer, code: str
):
    server.http_error_sequence.append(
        (400, {"error": {"code": code, "message": "Invalid request structure."}}, {})
    )
    with pytest.raises(BadRequestError) as caught:
        create(client, idempotency_key=f"{code}-key")

    assert caught.value.code == code
    assert caught.value.status_code == 400
    assert server.chat_posts == 1


def test_same_key_different_credential_conflicts_without_replay(server: MockServer):
    first_client = make_sync_client(server, api_key="ntw_credential_a")
    second_client = make_sync_client(server, api_key="ntw_credential_b")
    create(first_client, idempotency_key="credential-bound-key")

    with pytest.raises(IdempotencyConflictError) as caught:
        create(second_client, idempotency_key="credential-bound-key")

    assert caught.value.code == "idempotency_conflict"
    assert server.executions == 1
    assert server.replays == 0
    assert server.new_financial_rows == 1
    assert server.new_metering_rows == 1
