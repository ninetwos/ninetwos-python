<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ninetwos/ninetwos-docs/main/public/media/ninetwos-white.svg">
    <img alt="NineTwo's" src="https://raw.githubusercontent.com/ninetwos/ninetwos-docs/main/public/media/ninetwos-black.svg" width="220">
  </picture>
</p>

# NineTwo's Python SDK

The official Python SDK for NineTwo's inference API.

[![PyPI](https://img.shields.io/pypi/v/ninetwos?label=PyPI)](https://pypi.org/project/ninetwos/) [![Python](https://img.shields.io/pypi/pyversions/ninetwos)](https://pypi.org/project/ninetwos/) [![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

[Documentation](https://docs.ninetwos.com) · [Console](https://console.ninetwos.com) · [API reference](https://docs.ninetwos.com/docs/api-reference) · [Releases](https://github.com/ninetwos/ninetwos-python/releases)

## Installation

```bash
python -m pip install ninetwos==0.1.0rc1
```

Python 3.10 or newer is required.

## Quick start

Set `NINETWOS_API_KEY`, discover the models available to your project, and make
a request:

```python
from ninetwos import Ninetwos

with Ninetwos() as client:
    model = client.models.retrieve("your-model-id")
    max_output = model.recommended_max_completion_tokens
    if max_output is None:
        raise RuntimeError("The selected model did not advertise a safe output cap.")
    result = client.chat.completions.create(
        model=model.id,
        messages=[{"role": "user", "content": "Hello"}],
        max_completion_tokens=max_output,
    )
    print(result.output_text)
    print(result.usage)
```

The API origin defaults to `https://api.ninetwos.com`. Set
`NINETWOS_BASE_URL` only when you need an approved alternate origin.

### Async

```python
from ninetwos import AsyncNinetwos

async with AsyncNinetwos() as client:
    model = await client.models.retrieve("your-model-id")
    max_output = model.recommended_max_completion_tokens
    if max_output is None:
        raise RuntimeError("The selected model did not advertise a safe output cap.")
    result = await client.chat.completions.create(
        model=model.id,
        messages=[{"role": "user", "content": "Hello"}],
        max_completion_tokens=max_output,
    )
    print(result.output_text)
```

### Streaming

```python
with Ninetwos() as client:
    model = client.models.retrieve("your-model-id")
    max_output = model.recommended_max_completion_tokens
    if max_output is None:
        raise RuntimeError("The selected model did not advertise a safe output cap.")
    stream = client.chat.completions.create(
        model=model.id,
        messages=[{"role": "user", "content": "Write a haiku"}],
        max_completion_tokens=max_output,
        stream=True,
        stream_options={"include_usage": True},
    )
    with stream:
        for chunk in stream:
            print(chunk.output_text, end="", flush=True)
    print("\nusage:", stream.usage)
```

## Capabilities

- Synchronous and asynchronous clients with the same API.
- Dynamic model discovery and capability limits.
- Model-defined reasoning identifiers discovered per model; future values pass through unchanged.
  The literal `default` is a UI-only selection and is rejected on the wire; omit `reasoning_effort` instead.
- Chat completions, streaming, and safe same-key replay.
- Request lookup, usage records, and server-authoritative settlement state.
- Versioned shared agent configurations, library entries, and durable executions.
- Strict request validation before network dispatch.
- Bounded, same-key retry and recovery for ambiguous outcomes.

### API surface

| Resource | Method | Endpoint |
| --- | --- | --- |
| Models | `client.models.list()` | `GET /v1/models` |
| Models | `client.models.retrieve(id)` | Filter over `GET /v1/models` |
| Chat | `client.chat.completions.create(...)` | `POST /v1/chat/completions` |
| Chat stream | `client.chat.completions.create(..., stream=True)` | SSE `POST /v1/chat/completions` |
| Request state | `client.requests.retrieve(id)` | `GET /v1/requests/{id}` |
| Usage | `client.usage.list(...)` | `GET /v1/usage` |
| Service status | `client.status.retrieve()` | `GET /api/v1/status` |
| Agents | `client.agents.list()` / `retrieve(id)` | `GET /api/account/agents[/{id}]` |
| Agents | `client.agents.create(config)` / `update(...)` | `POST /api/account/agents[/{id}]` |
| Agent executions | `client.agents.executions.create(...)` | `POST /api/account/agents/executions` |
| Agent executions | `client.agents.executions.list()` / `retrieve(id)` | `GET /api/account/agents/executions[/{id}]` |

`max_completion_tokens` is the canonical output limit. The `max_tokens` alias is
used only when the canonical field is absent or null. Unknown top-level fields
are accepted for forward compatibility; `stream_options` accepts only a boolean
`include_usage`.

## Authentication and configuration

`Ninetwos()` reads:

- `NINETWOS_API_KEY` — project-scoped API key.
- `NINETWOS_BASE_URL` — optional API origin, default
  `https://api.ninetwos.com`.

You can also pass `api_key` and `base_url` explicitly. Keys must stay
server-side; do not embed them in browser or mobile applications.

## Shared agents and executions

Agent configuration APIs use a scoped `ntwd_` CLI/device token as `api_key`.
This is separate from an inference API key and is authorized server-side for
the device's organization/project.

```python
from ninetwos import Ninetwos

with Ninetwos(api_key=os.environ["NINETWOS_DEVICE_TOKEN"]) as client:
    agents = client.agents.list().agents
    execution = client.agents.execute(
        agent_id=agents[0].id,
        input="Review the authorized repository scope",
        idempotency_key="review-2026-12-16",
    )
    current = client.agents.executions.retrieve(execution.id)
```

`client.agents.create(config)`, `update(agent_id, expected_version=..., config=...)`,
`instantiate(library_id)` and the execution `list`/`cancel` methods operate on
the same `ninetwos.agent/v1` records as the Console, CLI, and authorized
workers. The SDK does not contain another agent engine.

## Idempotency, retries, and recovery

Each logical operation has one idempotency key and one canonical payload.
Safe retries reuse both. Reusing a key with different content raises
`IdempotencyConflictError`; ambiguous post-dispatch outcomes are recovered via
request lookup and same-key replay, never a blind new-key execution.

```python
from ninetwos import Ninetwos

with Ninetwos() as client:
    try:
        model = client.models.retrieve("your-model-id")
        result = client.chat.completions.create(
            model=model.id,
            messages=[{"role": "user", "content": "Process order 123"}],
            max_completion_tokens=1024,
            context_profile="standard",
            reasoning_effort="minimal",
            idempotency_key="order-123-attempt-1",
        )
    except Exception as error:
        print(type(error).__name__, error)
```

Errors expose the server code, request id, retry classification, and optional
recovery state. `OutcomeUnknownError` means the server outcome could not be
established authoritatively; do not create a new operation blindly.

## Development

```bash
python -m pip install -e '.[dev]'
python -m pytest -q
python -m ruff check src tests scripts
python scripts/check_dependencies.py
python -m build
python -m twine check dist/*
```

The test suite uses `httpx.MockTransport` with a stateful mock gateway to
exercise retry, recovery, idempotency, and SSE state machines offline.

## Support and security

- [Documentation](https://docs.ninetwos.com)
- [Security policy](SECURITY.md)
- [Contributing](CONTRIBUTING.md)
- [Support](SUPPORT.md)

## License

MIT © NineTwo's. See [LICENSE](LICENSE).
