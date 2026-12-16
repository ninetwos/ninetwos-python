# Public contract integration

The SDK implements the NineTwo's public API contract. The contract is published
as a versioned artifact in the
[ninetwos-docs releases](https://github.com/ninetwos/ninetwos-docs/releases/tag/public-contract-v0.5.0).

## Implemented contract areas

| Area | SDK behavior |
| --- | --- |
| Models | Dynamic `capabilities` on `GET /v1/models`, including context and output limits. |
| Context | `context_profile` selects a context budget of the same model identity; available profile ids and limits come from `GET /v1/models`. |
| Reasoning | `reasoning_effort` is a model-defined string. The SDK validates its wire-safe shape and passes `none`, `minimal`, `xhigh`, `max`, and future identifiers unchanged; omission remains omitted. The literal `default` is a UI-only selection and is rejected on the wire. Supported values come from each model's `reasoning_efforts`/`default_reasoning_effort`. |
| Output tokens | `max_completion_tokens` is canonical; `max_tokens` is a nullish-fallback alias. |
| Validation | Structural request and `stream_options` validation happens before replay or HTTP. |
| Idempotency | Strict 1–200 character keys; one key and one canonical payload per logical operation. |
| Errors | Coded `{ "error": { code, message, details? } }` envelope with retry classification. |
| Recovery | Same-key replay and request lookup; ambiguous outcomes are never blindly re-executed. |
| Streaming | SSE with settlement-ordered `[DONE]`; settled streams replay as JSON completions. |
| Usage | Server-authoritative `summary` and records from `GET /v1/usage`. |

## Retry alignment

- Retry with the same key after delay for rate limits, concurrency limits, and
  transient serving failures.
- Never retry `idempotency_conflict`, `terminal_outcome`, or definite
  pre-dispatch refusals.
- Treat `inference_outcome_unknown`, unrecognized 503s, 408/500/502/504, and
  post-send transport failures as ambiguous and recover with the same key.

## Development fixtures

`tests/mock_server.py` mirrors the public contract: dynamic capabilities,
strict coded errors, post-admission request ids, terminal outcomes, idempotent
replay, and SSE framing. Fixture values are test inputs, not protocol
constants; the SDK never hardcodes model identity, output caps, or reasoning
budgets. Discovery HTTP failures and malformed discovery payloads are surfaced
as explicit errors; there is no first-model/bootstrap fallback.

## Validation

Run the full suite on Python 3.10–3.13, build the wheel and sdist, check package
metadata, and verify clean installs. See the repository README for the exact
commands.
