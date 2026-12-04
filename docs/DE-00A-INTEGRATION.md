# DE-00A contract integration notes

The SDK now implements the qualified public contract from
`ninetwos/ninetwos-platform` branch `de-00a/public-api-contract` at
`a217bca27ff9e390c8ea3bb7d5e6676ece681e8a`:

- `docs/api/openapi.yaml`
- `docs/api/fixtures/contract.json`
- `docs/api/fixtures/error-catalog.json`
- `docs/api/fixtures/idempotency-cases.json`
- `docs/api/fixtures/model-capabilities.json`
- `docs/api/fixtures/sse-events.json`
- `docs/api/DEFECTS.md`

The contract clone is read-only and is not part of this repository.

## What is implemented

| Contract area | SDK location |
| --- | --- |
| Dynamic `capabilities` on `GET /v1/models` | `_types.ModelCapabilities` (`limits.context_window.{profile,serving,effective}`, `limits.max_output_tokens.{profile,serving,effective,recommended}`, `features.*`), `Model.recommended_max_completion_tokens`, `Model.effective_context_window`, `Model.supports_streaming`, `client.models.retrieve()` |
| Canonical/alias output tokens | `_canonical.canonicalize_chat_request`: `max_completion_tokens ?? max_tokens`; canonical value wins; nullish fallback; normalized to `max_completion_tokens` before hashing |
| Unknown top-level fields | Accepted and ignored for validation/idempotency; `extra_body=` is available for forward-compatible callers |
| Strict `stream_options` | Only boolean `include_usage`; `{}` valid; unknown/non-boolean values raise `RequestValidationError(code="invalid_stream_options")` |
| Strict idempotency keys | 1–200 printable non-whitespace ASCII; local rejection uses `code="idempotency_key_required"` |
| Single coded error envelope | `_errors.parse_error_body` / `build_api_error` parse `{error:{code,message,details?}}`; `APIError.details` preserves `details` |
| 409 distinction | `idempotency_conflict` -> `IdempotencyConflictError` (never retried); `execution_in_progress` / `execution_already_processing` -> retry same key after delay; `terminal_outcome` -> `TerminalOutcomeError` (new key required) |
| Post-admission `X-Request-Id` | Captured on every response and exposed on errors and `ResponseMeta.request_id`; used by recovery |
| `inference_unavailable` | `InferenceUnavailableError`; definite pre-dispatch refusal, no automatic retry |
| `inference_outcome_unknown` | Ambiguous recovery via same-key replay + request-status polling; never blind-restarted |
| Terminal replay | Released/rejected executions raise `TerminalOutcomeError`; the SDK does not create a new key automatically |
| SSE | `text/event-stream`, `private, no-store`, optional `UsageEvent`, `[DONE]` only after settlement; no SSE error frame; `reasoning_content` passthrough is exposed but not accumulated |
| Request lookup | `client.requests.retrieve()`; canonical UUID errors are `400 invalid_id` |
| Usage | `client.usage.list(from_date, to_date, key)` with authoritative `summary` and `data` |
| Status | `client.status.retrieve()` -> `GET /api/v1/status` |

## Retry classification alignment

The DE-00A error catalogue is mapped in `_retry.py` and `_errors.py`:

- Same key after delay: 429 `rate_limit_exceeded` / `rate_limited` /
  `concurrency_limit`; 503 `model_unavailable`, `serving_unavailable`,
  `tokenizer_unavailable`, `streaming_unavailable`,
  `completed_evidence_unavailable`, `reservation_unconfirmed`,
  `service_unavailable`; 409 `execution_in_progress` and
  `execution_already_processing`.
- Never retry: 409 `idempotency_conflict` and `terminal_outcome`; 503
  `inference_unavailable`; 503 `serving_revision_mismatch` (operator);
  validation/auth/funding/permission errors.
- Ambiguous recovery (no blind re-dispatch): `inference_outcome_unknown`,
  unrecognized 503s, 408/500/502/504, and post-send transport failures.

The transport state machine itself is unchanged from the hand-qualified
implementation: one logical operation identity, one idempotency key, exact
canonical bytes across retries, replay-based recovery, bounded unresolved
outcomes, and no blind stream restart.

## Fixture values are not constants

`fixtures/model-capabilities.json` records current implementation values
(commercial 4096/32768, serving 8192/98304, reasoning budget 512). They are
used in tests only. The SDK has no hardcoded output cap, context window,
reasoning budget, or model identity; callers must use the discovered
`capabilities.limits.*.effective/recommended` values and `model.id`.

## Remaining follow-ups / decisions

- `reasoning_content` remains an unstable backend passthrough (DE-00A-06).
  It is exposed on messages/deltas but not accumulated or metered. Decide
  later whether to persist/model it or strip it consistently.
- Capability `effective`/`recommended` values are advisory; server
  enforcement remains profile-based (DE-00A-05).
- The public API has no idempotency-key lookup endpoint. Same-key/same-payload
  retry remains the supported no-ID recovery mechanism.
- Private/operator/internal OpenAPI documents remain inventory-grade and are
  intentionally out of scope for this public SDK.
- `streaming_unavailable` is classified as same-key retryable per the
  catalogue. Retrying the identical streaming payload is safe; callers may
  also choose to retry without streaming as a new logical request.

## Test fixtures

`tests/mock_server.py` mirrors the qualified contract: dynamic capabilities,
strict coded errors, `X-Request-Id` on post-admission failures, terminal
outcomes, idempotent replay, and SSE framing. The suite covers:

- dynamic capability parsing and model lookup;
- canonical/alias precedence and nullish fallback;
- unknown top-level field handling and strict `stream_options`;
- strict idempotency-key validation;
- 409 conflict vs in-progress retry behavior and `X-Request-Id`;
- terminal and refused outcomes without automatic retry;
- same-key/payload recovery and replay without re-execution;
- concurrent duplicate coalescing;
- interrupted streams without blind restart;
- `reasoning_content` passthrough without output/usage contamination.

## Release checklist

1. Keep the version pre-release until packaging and the qualified contract
   are approved; do not publish to PyPI from this tree.
2. Re-run the full suite on Python 3.10 and 3.12, ruff, dependency checks,
   build, twine check, and clean-install smoke after any contract change.
3. Apply the local-only CI commit (see README "CI status") with a
   workflow-scoped credential.