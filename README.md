# ninetwos-python

Pre-release Python 3.10+ SDK for the NINETWO inference API. **This package is
not published to PyPI.** It implements the DE-00A public contract from
`ninetwos/ninetwos-platform` branch `de-00a/public-api-contract` at
`4103ec16519fedafaad0cc4b12b09277c2a4e5a9` (PR #18;
`docs/api/openapi.yaml` and `docs/api/fixtures/*.json`).

- Package name: `ninetwos`
- Version: `0.1.0rc1` (pre-release only)
- Transport: [`httpx`](https://www.python-httpx.org/) (sync and async)
- License: MIT

## Install (from source)

```bash
python -m pip install -e .
# or build and install the wheel
python -m build
python -m pip install dist/ninetwos-0.1.0rc1-py3-none-any.whl
```

## Dynamic model discovery

`GET /v1/models` is the availability and limits authority. Do not hardcode
model identity, 4096/8192 output caps, or the 512-token serving reasoning
budget. Discover the model and its versioned capabilities:

```python
from ninetwos import Ninetwos

with Ninetwos(
    api_key="ntw_...",                 # or NINETWOS_API_KEY
    base_url="https://api.ninetwos.com",  # or NINETWOS_BASE_URL / NINETWOS_URL
) as client:
    models = client.models.list()
    model = models.data[0]             # may be empty; handle that case

    caps = model.capabilities
    print(model.id)
    print(caps.limits.context_window.effective)
    print(caps.limits.max_output_tokens.recommended)
    print(caps.features.streaming, caps.features.cancellation)

    result = client.chat.completions.create(
        model=model.id,
        messages=[{"role": "user", "content": "Hello"}],
        max_completion_tokens=model.recommended_max_completion_tokens or 128,
        idempotency_key="order-123-attempt-1",  # optional; generated if omitted
    )
    print(result.output_text)
    print(result.usage)             # server-authoritative usage
    print(result.request_id)        # server execution id
    print(result.meta.operation_id)  # caller-visible logical operation id
```

`client.models.retrieve(model_id)` is a convenience filter over the same
authoritative list; it does not call a non-existent single-model endpoint.

### Async

```python
from ninetwos import AsyncNinetwos

async with AsyncNinetwos(api_key="ntw_...", base_url="https://api.ninetwos.com") as client:
    models = await client.models.list()
    model = models.data[0]
    result = await client.chat.completions.create(
        model=model.id,
        messages=[{"role": "user", "content": "Hello"}],
        max_completion_tokens=model.recommended_max_completion_tokens or 128,
    )
    print(result.output_text)
```

### Streaming

```python
model = client.models.list().data[0]
stream = client.chat.completions.create(
    model=model.id,
    messages=[{"role": "user", "content": "Tell me a story"}],
    max_completion_tokens=model.recommended_max_completion_tokens or 256,
    stream=True,
    stream_options={"include_usage": True},
)
with stream:
    for chunk in stream:
        print(chunk.output_text, end="", flush=True)
print("\nusage:", stream.usage)  # only if the server sent a usage frame
```

Async streaming uses `stream = await client.chat.completions.create(..., stream=True)`
followed by `async for chunk in stream` (or `async with stream`).

## Qualified API surface

| Resource | Method | Endpoint |
| --- | --- | --- |
| Models | `client.models.list()` | `GET /v1/models` |
| Models | `client.models.retrieve(id)` | client-side filter over `GET /v1/models` |
| Chat | `client.chat.completions.create(...)` | `POST /v1/chat/completions` |
| Chat (stream) | `client.chat.completions.create(..., stream=True)` | SSE `POST /v1/chat/completions` |
| Request lookup | `client.requests.retrieve(id)` | `GET /v1/requests/{id}` |
| Usage/charges | `client.usage.list(from_date=..., to_date=..., key=...)` | `GET /v1/usage` |
| Status | `client.status.retrieve()` | `GET /api/v1/status` |

Supported request fields are `model`, `messages` (system/user/assistant text),
`max_completion_tokens` (canonical) or `max_tokens` (alias), `temperature`,
`top_p`, `stop`, `reasoning_effort` (`low`/`xhigh`), `stream`, and
`stream_options.include_usage`. Unknown top-level fields are accepted and
ignored for validation and idempotency; `extra_body={...}` is available for
forward-compatible callers and is not sent or hashed. `stream_options` is
strict: only a boolean `include_usage` is accepted, `{}` is valid, and unknown
properties are rejected. `stream` must be a boolean; non-boolean values are
rejected with `invalid_stream` and are never coerced.

`max_completion_tokens` wins whenever it is present and non-null. The
`max_tokens` alias is used only when the canonical field is absent or null;
the two spellings normalize to the same canonical payload. A present invalid
canonical value (for example `0` or `"100"`) does not fall back to the alias.

Responses preserve unknown server fields in `raw`. `reasoning_content` is
exposed as an unstable passthrough on assistant messages and streaming deltas;
it is not accumulated into `output_text` or `stream.partial_content` and is not
separately metered.

## One logical operation, one key, one canonical payload

Every call to `chat.completions.create` creates one caller-visible logical
operation:

- `operation_id` — SDK-generated UUID, stable across all retries/replays of
  that logical operation.
- `idempotency_key` — generated once per operation unless you supply one.
  It must be 1–200 printable, non-whitespace ASCII characters (no spaces or
  control characters). Safe retries and ambiguous-outcome recovery reuse it.
- `payload_sha256` — SHA-256 of the exact canonical JSON bytes sent on every
  attempt. The SDK never re-serializes or mutates the payload between
  attempts.

To manually replay the same logical operation (for example from another
process), pass the **same** `idempotency_key` and **identical** parameters.
The gateway returns the stored result without executing again. Reusing a key
with different canonical bytes returns `409 idempotency_conflict`; the SDK
raises `IdempotencyConflictError` and never retries it. The SDK also detects
this locally when it has seen the key before.

A new logical operation must use a new key. Do not use a fresh key to retry an
operation whose outcome is unknown. Key reuse with a different credential in
the same project is also a `409 idempotency_conflict`; there is no
cross-credential replay, dispatch, or charge.

## Retry and recovery policy

All public errors use the single coded envelope
`{"error":{"code":"...","message":"..."}}` (with optional `details`). The
SDK exposes the code, message, `X-Request-Id`, `Retry-After`, and retry
classification on every error.

| Failure | SDK behavior |
| --- | --- |
| Connect error / connect timeout / pool timeout | Retry with same key + bytes (bounded exponential backoff + jitter) |
| HTTP 429 (`rate_limit_exceeded`, `rate_limited`, `concurrency_limit`) | Retry same key/payload, honoring `Retry-After` when present |
| HTTP 503 `model_unavailable`, `serving_unavailable`, `tokenizer_unavailable`, `streaming_unavailable`, `completed_evidence_unavailable`, `reservation_unconfirmed`, `service_unavailable` | Retry same key/payload, honoring `Retry-After` |
| HTTP 409 `execution_in_progress` / `execution_already_processing` | Retry same key/payload after delay; `X-Request-Id` identifies the execution |
| HTTP 409 `idempotency_conflict` | Raise `IdempotencyConflictError`; **never retry**, no dispatch occurred |
| HTTP 409 `terminal_outcome` | Raise `TerminalOutcomeError`; use a new key only for a new logical request |
| HTTP 503 `inference_unavailable` | Raise `InferenceUnavailableError`; the reservation was released and the key is terminal |
| HTTP 503 `serving_revision_mismatch` | Raise without retry; operator investigation required |
| HTTP 400/401/402/403/404/413/422 | Raise normalized error; no retry |
| HTTP 408/500/502/504, unrecognized 503, `inference_outcome_unknown` | **Ambiguous after dispatch** — do not blind-retry; recover via idempotent replay and `GET /v1/requests/{id}` |
| Read/write timeout or connection loss after sending | **Ambiguous** — same recovery path |
| Recovery cannot obtain an authoritative result | Raise `OutcomeUnknownError` with `request_id`, `request_status`, operation identity, and reconciliation guidance |
| Concurrent same-key call in this client | Coalesce with the in-flight operation (non-streaming); no second HTTP execution |
| Concurrent same-key call from another client/process | Server returns 409 `execution_in_progress`; SDK retries the same key within `max_retries`, then raises `RequestInProgressError` with the server request id |
| Streaming response lost before or after headers | **Never restart the stream.** Status lookup only; raise `StreamInterruptedError` or `OutcomeUnknownError` |

`max_retries` (default 2) applies only to safe retries. Recovery is bounded by
`recovery_timeout` (default 30s), `recovery_max_attempts` (default 4), and
`recovery_poll_interval` (default 1s). Set `recovery_enabled=False` to disable
replay recovery; ambiguous outcomes then raise `OutcomeUnknownError`
immediately.

### What recovery does

For non-streaming ambiguous outcomes, the SDK replays the **identical**
canonical payload with the **identical** idempotency key. The gateway either
returns the stored completion (no second execution), reports
`execution_in_progress` (the SDK waits and consults the request-status
endpoint), or reports a terminal state. If the result is still not
authoritative, the SDK stops with `OutcomeUnknownError` rather than looping.

`X-Request-Id` is captured from successful responses and from every
post-admission error that carries it (in-progress/processing 409s,
post-reservation concurrency 429s, post-dispatch 503s). It is exposed on the
error and on `ResponseMeta.request_id`.

### Durable replay during outages

Replay identity is resolved before endpoint resolution, health checks,
tokenization, rate limiting, or new charging. A completed request can therefore
be replayed during a model/serving outage when durable replay evidence exists,
and replay creates no new financial or metering rows. New rows persist a
canonical payload digest; historical settled rows may be verified from
immutable metering evidence, and rows without durable evidence fall back to the
live path rather than guessing. A completed request that was originally
streaming is replayed as a normal JSON `chat.completion`, never as an invented
SSE replay.

## Streaming and cancellation semantics

- The SDK requires the SSE `[DONE]` terminal marker. EOF without it, malformed
  JSON, or a mid-stream transport failure raises `StreamInterruptedError`
  (or `StreamProtocolError`) with the request id, partial content, and chunk
  count. It never restarts a partially consumed stream.
- SSE responses use `Cache-Control: private, no-store`. Unknown SSE fields are
  ignored; `reasoning_content` is exposed as an unstable passthrough but is
  not accumulated into the visible answer.
- `stream.close()`, context-manager exit, or dropping the iterator is a
  **local abort only**. It closes the local HTTP response. It does **not**
  call a cancellation endpoint, and this SDK does not claim that a public
  cancellation endpoint exists.
- Server execution and settlement are independent of local abort. The server
  may continue executing and may finalize usage/charges. Use
  `client.requests.retrieve(request_id)` and `client.usage.list()` to
  determine the authoritative outcome.
- If a completed streaming request is replayed with the same key, the gateway
  returns the stored non-SSE completion. The SDK exposes it as a one-chunk
  `Stream` with `replay=True` and `replayed_completion` set; it does not
  re-execute the request or pretend it is a live stream.
- Usage is only taken from server usage frames. If the server sends no usage
  frame, `stream.usage` is `None`; the SDK never estimates tokens or charges
  from text.

## Errors

All errors derive from `NinetwosError`:

- `APIStatusError` — HTTP error, with `status_code`, `code`, `message`,
  `details`, `request_id`, `retry_after`, `retryable`, `ambiguous`, and
  `operation`. Specific subclasses include `BadRequestError`,
  `AuthenticationError`, `InsufficientFundsError`, `PermissionDeniedError`,
  `NotFoundError`, `ConflictError`, `RateLimitError`,
  `InternalServerError`, `ServiceUnavailableError`, etc.
- `IdempotencyConflictError` — same key, different canonical payload; never
  retried.
- `RequestInProgressError` — in-progress/processing duplicate; retryable with
  the same key within the retry budget.
- `TerminalOutcomeError` — released/rejected execution; use a new key for a
  new logical request.
- `InferenceUnavailableError` — definite pre-dispatch refusal; the key is
  terminal.
- `APIConnectionError` / `APITimeoutError` — transport failures.
- `OutcomeUnknownError` — ambiguous outcome that could not be resolved
  authoritatively; do not blind-retry with a new key.
- `StreamInterruptedError` / `StreamProtocolError` — established stream lost
  or violated the SSE contract.
- `RequestValidationError` — local validation of the qualified request
  subset; carries a contract-style `code` such as `invalid_stream_options`.

## Usage and charges

Usage, charges, and request state are **server-authoritative**. The SDK only
parses server responses; it never calculates billable usage, prices, or
balances from local text. `client.usage.list()` returns the server's
`summary` aggregate and immutable metering records for the requested window.

## OpenAI-client compatibility notes

The gateway exposes an OpenAI-compatible subset, and this repository includes
optional offline tests that point the OpenAI Python client at an
`httpx.MockTransport` fixture. Those tests verify that the response/SSE shapes
parse in the OpenAI client. They **do not** establish drop-in replacement or
full parity:

- No Responses API, files, hosted tools, function/tool calling, structured
  outputs, logprobs, or legacy completions surface.
- `max_completion_tokens` is canonical; `max_tokens` is accepted as a
  nullish-fallback alias.
- `reasoning_effort` is limited to `low`/`xhigh`; `reasoning_content` is an
  unstable passthrough, not a stable SDK field.
- Unknown top-level request fields are ignored; `stream_options` rejects
  unknown properties; non-boolean `stream` values are rejected, not coerced.
- Errors, idempotency, request lookup, and usage are NINETWO-specific.

Run the optional compatibility tests with:

```bash
python -m pip install -e '.[openai-compat]'
python -m pytest tests/test_openai_compat.py
```

## Development

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
python -m ruff check src tests scripts
python scripts/check_dependencies.py
python -m build
python -m twine check dist/*
```

Tests use `httpx.MockTransport` with a stateful mock gateway. They exercise
the SDK's real retry, recovery, idempotency, and SSE state machines, not just
mocked success responses.

## CI status

The CI workflow (tests on Python 3.10–3.13, build, package checks, clean
install checks) is maintained in a **separate local-only commit** in this
working tree. It cannot be pushed with the credential available to this
agent because that credential lacks the GitHub `workflow` scope. The source,
tests, and docs branch is pushed without `.github/workflows`; the exact local
CI commit is reported in the draft PR and task handoff. Add that commit once
a workflow-scoped credential is available.

## Contract integration notes

See [docs/DE-00A-INTEGRATION.md](docs/DE-00A-INTEGRATION.md) for the DE-00A
mapping and the remaining follow-ups (`reasoning_content` stability,
advisory-vs-enforced capability limits, and private/operator spec scope).
Transport/retry/streaming financial semantics remain the hand-qualified core.

## License

MIT — see [LICENSE](LICENSE).