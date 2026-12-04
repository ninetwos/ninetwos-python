# ninetwos-python

Pre-release Python 3.10+ SDK for the NINETWO inference API. **This package is
not published to PyPI.** The public resource interfaces are provisional until
DE-00A freezes the qualified contract; the retry, idempotency, streaming, and
recovery semantics are the stable core of this implementation.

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

## Quick start

```python
from ninetwos import Ninetwos

with Ninetwos(
    api_key="ntw_...",                 # or NINETWOS_API_KEY
    base_url="https://api.ninetwos.com",  # or NINETWOS_BASE_URL / NINETWOS_URL
) as client:
    models = client.models.list()

    result = client.chat.completions.create(
        model="zuv-0.5",
        messages=[{"role": "user", "content": "Hello"}],
        max_completion_tokens=128,
        idempotency_key="order-123-attempt-1",  # optional; generated if omitted
    )
    print(result.output_text)
    print(result.usage)          # server-authoritative usage
    print(result.request_id)     # server execution id
    print(result.meta.operation_id)  # caller-visible logical operation id
```

### Async

```python
from ninetwos import AsyncNinetwos

async with AsyncNinetwos(api_key="ntw_...", base_url="https://api.ninetwos.com") as client:
    result = await client.chat.completions.create(
        model="zuv-0.5",
        messages=[{"role": "user", "content": "Hello"}],
        max_completion_tokens=128,
    )
    print(result.output_text)
```

### Streaming

```python
stream = client.chat.completions.create(
    model="zuv-0.5",
    messages=[{"role": "user", "content": "Tell me a story"}],
    max_completion_tokens=512,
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

## Provisional API surface

| Resource | Method | Endpoint |
| --- | --- | --- |
| Models | `client.models.list()` | `GET /v1/models` |
| Chat | `client.chat.completions.create(...)` | `POST /v1/chat/completions` |
| Chat (stream) | `client.chat.completions.create(..., stream=True)` | SSE `POST /v1/chat/completions` |
| Request lookup | `client.requests.retrieve(id)` | `GET /v1/requests/{id}` |
| Usage/charges | `client.usage.list(from_date=..., to_date=..., key=...)` | `GET /v1/usage` |

Supported request fields are the gateway's validated subset: `model`,
`messages` (system/user/assistant text), `max_completion_tokens` (or the
`max_tokens` alias), `temperature`, `top_p`, `stop`, `reasoning_effort`
(`low`/`xhigh`), `stream`, and `stream_options.include_usage`. Unknown OpenAI
fields are not sent. Responses preserve unknown server fields in `raw` for
forward compatibility.

## One logical operation, one key, one canonical payload

Every call to `chat.completions.create` creates one caller-visible logical
operation:

- `operation_id` — SDK-generated UUID, stable across all retries/replays of
  that logical operation.
- `idempotency_key` — generated once per operation unless you supply one.
  Safe retries and ambiguous-outcome recovery reuse it.
- `payload_sha256` — SHA-256 of the exact canonical JSON bytes sent on every
  attempt. The SDK never re-serializes or mutates the payload between
  attempts.

To manually replay the same logical operation (for example from another
process), pass the **same** `idempotency_key` and **identical** parameters.
The gateway returns the stored result without executing again. Reusing a key
with different canonical bytes raises `IdempotencyConflictError`; the SDK
detects this locally when it has seen the key before and maps a server
conflict response to the same error.

A new logical operation must use a new key. Do not use a fresh key to retry an
operation whose outcome is unknown.

## Retry and recovery policy

| Failure | SDK behavior |
| --- | --- |
| Connect error / connect timeout / pool timeout | Retry with same key + bytes (bounded exponential backoff + jitter) |
| HTTP 429 (rate/concurrency limit) | Retry, honoring `Retry-After` |
| HTTP 503 with pre-dispatch code (`model_unavailable`, `serving_unavailable`, `tokenizer_unavailable`, `inference_unavailable`, …) | Retry, honoring `Retry-After` |
| HTTP 400/401/402/403/404/409/413/422 | Raise normalized error; no retry |
| HTTP 408/500/502/504, unknown 503, `inference_outcome_unknown` | **Ambiguous after dispatch** — do not blind-retry; recover via idempotent replay and `GET /v1/requests/{id}` |
| Read/write timeout or connection loss after sending | **Ambiguous** — same recovery path |
| Recovery cannot obtain an authoritative result | Raise `OutcomeUnknownError` with `request_id`, `request_status`, operation identity, and reconciliation guidance |
| Concurrent same-key call in this client | Coalesce with the in-flight operation (non-streaming); no second HTTP execution |
| Concurrent same-key call from another client/process | Server returns 409 `execution_in_progress`; SDK raises `RequestInProgressError` with the server request id |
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

## Streaming and cancellation semantics

- The SDK requires the SSE `[DONE]` terminal marker. EOF without it, malformed
  JSON, or a mid-stream transport failure raises `StreamInterruptedError`
  (or `StreamProtocolError`) with the request id, partial content, and chunk
  count. It never restarts a partially consumed stream.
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
  `request_id`, `retry_after`, `retryable`, `ambiguous`, and `operation`.
  Specific subclasses include `BadRequestError`, `AuthenticationError`,
  `InsufficientFundsError`, `PermissionDeniedError`, `NotFoundError`,
  `ConflictError`, `RateLimitError`, `InternalServerError`,
  `ServiceUnavailableError`, etc.
- `IdempotencyConflictError` — same key, different canonical payload.
- `RequestInProgressError` — server/local concurrent duplicate.
- `APIConnectionError` / `APITimeoutError` — transport failures.
- `OutcomeUnknownError` — ambiguous outcome that could not be resolved
  authoritatively; do not blind-retry with a new key.
- `StreamInterruptedError` / `StreamProtocolError` — established stream lost
  or violated the SSE contract.
- `RequestValidationError` — local validation of the provisional request
  subset.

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
- `max_completion_tokens` is required by the current gateway; `max_tokens` is
  accepted as an alias.
- `reasoning_effort` is limited to the gateway's `low`/`xhigh` values.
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

## What changes after DE-00A

See [docs/DE-00A-INTEGRATION.md](docs/DE-00A-INTEGRATION.md) for the contract
freeze integration checklist. Transport/retry/streaming semantics should
remain unchanged; request canonicalization, typed models, resource paths, and
error-code mappings are the expected integration points.

## License

MIT — see [LICENSE](LICENSE).