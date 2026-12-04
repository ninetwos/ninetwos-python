# DE-00A contract-freeze integration notes

This SDK was implemented against `ninetwos/ninetwos-platform` main at
`f49e10c579af0224d6e2458d3ee83a3223b1fb51`. DE-00A was developed
concurrently, so the public resource interfaces are provisional. This file
is the checklist for replacing the provisional contract with the qualified
one without rewriting financial semantics.

## Stable core (should not need rewrites)

- `src/ninetwos/_transport.py` — one logical operation identity, one
  idempotency key, exact canonical bytes, safe retry classification,
  ambiguous-outcome recovery, bounded unresolved outcome.
- `src/ninetwos/_streaming.py` — SSE parsing, terminal-marker requirement,
  no blind restart, local-abort vs server-settlement distinction.
- `src/ninetwos/_retry.py` — conservative retry classes.
- `src/ninetwos/_errors.py` — normalized error hierarchy (code mappings may
  need additions).

## Provisional surface (expected integration points)

| Area | Current assumption from platform main | What to change after DE-00A |
| --- | --- | --- |
| Base URL | Defaults to `https://api.ninetwos.com`; env `NINETWOS_BASE_URL` / `NINETWOS_URL` | Confirm canonical origin and environment variable names. |
| Model discovery | `GET /v1/models` -> `{object, data:[{id, object, owned_by, pricing?}]}` | Regenerate `Model`/`ModelPricing` fields and pricing representation if qualified. |
| Chat request | `model`, `messages[{role,content}]`, `max_completion_tokens` (or `max_tokens`), `temperature`, `top_p`, `stop`, `reasoning_effort` (`low`/`xhigh`), `stream`, `stream_options.include_usage` | Update `_canonical.py` validation/normalization and `ChatCompletionRequest`; add newly supported fields explicitly. Do not pass unknown fields silently. |
| Chat response | `id`, `object`, `created`, `model`, `choices[{index,message,finish_reason}]`, `usage{prompt_tokens,completion_tokens,total_tokens}` | Regenerate response dataclasses and `raw` compatibility handling. |
| Streaming | SSE `data:` frames of `chat.completion.chunk`, optional final `{usage:...}` frame, then `data: [DONE]`; `X-Request-Id` header | Update chunk parsing and any new terminal/error frame contract. Keep the rule that EOF without a verified terminal marker is an unknown outcome. |
| Request lookup | `GET /v1/requests/{id}` -> `{id,status,status_detail,input_tokens,output_tokens,finish_reason,...}` with statuses `queued/processing/completed/failed/cancelled/requires_review` | Update `RequestState` and the recovery state mapping in `_transport._recover` / `_stream_outcome_error`. |
| Usage | `GET /v1/usage?from=&to=&key=` -> `{object,summary,data[]}` | Update `UsageSummary`, `MeteringRecord`, and query parameter names. |
| Error envelope | `{error:{code,message}}` (plus legacy `{error: "string"}`) | Update `parse_error_body` and `_CODE_ERRORS`; add new typed subclasses only where callers need distinct handling. |
| Idempotency conflict | SDK-local conflict is deterministic; server conflict mapping expects 409 codes such as `idempotency_conflict`/`execution_in_progress` | If DE-00A defines a different status/code, update `_CODE_ERRORS` and `classify_status`. |
| Retryable pre-dispatch codes | `model_unavailable`, `serving_unavailable`, `serving_revision_mismatch`, `tokenizer_unavailable`, `inference_unavailable`, `capacity_exhausted`; 429 | Reconcile with the qualified error catalog. Only codes that guarantee no dispatch may be blindly retried. |
| Ambiguous codes | `inference_outcome_unknown`, unrecognized 503, 408/500/502/504 after send | Reconcile with qualified recovery contract; keep ambiguous outcomes out of blind retry. |

## Known platform caveats at the inspected commit

- The gateway's current same-key/different-payload path can surface as a
  generic 503 (`"The request could not be completed."`) when the conflict is
  detected inside financial reservation, rather than a stable 409 error code.
  The SDK's same-client local guard is deterministic. Cross-process conflicts
  should use a fresh key per logical operation and treat generic 503s as
  ambiguous. If DE-00A does not add a deterministic conflict code, document
  this limitation in the public contract.
- The request-status endpoint returns status/usage metadata, not the full
  completion body. Recovery therefore uses same-key idempotent replay to
  retrieve a completed response, not status polling alone.
- A replay of a streaming request returns a non-SSE `chat.completion` once
  settled. The SDK exposes this as a one-chunk replay (`replay=True`) rather
  than re-executing.

## Test fixtures to update

- `tests/mock_server.py` — stateful gateway double; update response shapes,
  status names, and conflict behavior to match the frozen contract.
- `tests/test_canonical.py` — canonical field set and validation.
- `tests/test_resources.py` — typed response fields and query parameters.
- `tests/test_retry_sync.py`, `tests/test_retry_async.py` — retryable and
  ambiguous code lists; recovery state machine.
- `tests/test_streaming.py` — SSE frame/terminal contract.
- `tests/test_openai_compat.py` — only if the qualified wire contract still
  claims OpenAI compatibility for the covered subset.

## Release checklist after freeze

1. Re-run the full suite against the updated mock contract.
2. Add contract tests against a staging/qualified endpoint (not production)
   if credentials are made available.
3. Update README compatibility notes to match the qualified surface.
4. Keep the version pre-release until the qualified contract and packaging
   are approved; do not publish to PyPI from this tree.
5. Apply the local-only CI commit (see README "CI status") with a
   workflow-scoped credential.