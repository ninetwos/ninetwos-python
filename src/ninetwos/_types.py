"""Typed request/response models for the provisional NINETWO API contract.

DE-00A is still being qualified. These models intentionally preserve unknown
server fields in ``raw`` so that a contract change does not discard data.
Response models are deliberately independent of the transport layer: the
qualified contract can be integrated by changing this module and the request
canonicalizer without touching retry/recovery semantics.
"""

from __future__ import annotations

import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict

if sys.version_info >= (3, 11):
    from typing import NotRequired, Required
else:  # pragma: no cover - exercised on Python 3.10
    from typing_extensions import NotRequired, Required

Role = Literal["system", "user", "assistant"]
ReasoningEffort = Literal["low", "xhigh"]
RequestStatus = Literal[
    "queued",
    "processing",
    "completed",
    "failed",
    "cancelled",
    "requires_review",
]
MeteringOutcome = Literal["completed", "cancelled", "infrastructure_failure"]


class ChatMessage(TypedDict):
    """A message in the supported OpenAI-compatible subset."""

    role: Required[Role]
    content: Required[str]


class StreamOptions(TypedDict, total=False):
    include_usage: bool


class ChatCompletionRequest(TypedDict, total=False):
    """Request body accepted by ``chat.completions.create``.

    ``model``, ``messages`` and ``max_completion_tokens`` are required by the
    current gateway. Optional fields mirror the server's validated subset.
    Unknown OpenAI fields are intentionally not part of this provisional type.
    """

    model: Required[str]
    messages: Required[Sequence[ChatMessage]]
    max_completion_tokens: Required[int]
    temperature: NotRequired[float]
    top_p: NotRequired[float]
    stop: NotRequired[Sequence[str]]
    reasoning_effort: NotRequired[ReasoningEffort]
    stream: NotRequired[bool]
    stream_options: NotRequired[StreamOptions]


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _str(value: Any, default: str = "") -> str:
    return value if isinstance(value, str) else default


def _opt_str(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _int(value: Any, default: int = 0) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else default


def _opt_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


@dataclass(frozen=True)
class ResponseMeta:
    """Caller-visible identity for one logical SDK operation.

    ``operation_id`` is generated once per logical operation. Retries and
    idempotent replays reuse it, the idempotency key and the exact canonical
    payload bytes. ``request_id`` is the server execution id once observed.
    """

    operation_id: str | None
    idempotency_key: str | None
    payload_sha256: str | None
    request_id: str | None
    attempts: int
    replayed: bool = False
    headers: Mapping[str, str] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class ModelPricing:
    currency: str
    input_per_million_tokens: str
    output_per_million_tokens: str

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ModelPricing:
        return cls(
            currency=_str(value.get("currency"), "USD"),
            input_per_million_tokens=_str(value.get("input_per_million_tokens")),
            output_per_million_tokens=_str(value.get("output_per_million_tokens")),
        )


@dataclass(frozen=True)
class Model:
    id: str
    object: str
    owned_by: str
    pricing: ModelPricing | None = None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Model:
        pricing = value.get("pricing")
        return cls(
            id=_str(value.get("id")),
            object=_str(value.get("object"), "model"),
            owned_by=_str(value.get("owned_by")),
            pricing=ModelPricing.from_dict(pricing) if isinstance(pricing, Mapping) else None,
            raw=dict(value),
        )


@dataclass(frozen=True)
class ModelList:
    object: str
    data: list[Model]
    meta: ResponseMeta | None = field(default=None, repr=False)
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], meta: ResponseMeta | None = None) -> ModelList:
        return cls(
            object=_str(value.get("object"), "list"),
            data=[Model.from_dict(item) for item in _list(value.get("data")) if isinstance(item, Mapping)],
            meta=meta,
            raw=dict(value),
        )


@dataclass(frozen=True)
class CompletionUsage:
    """Server-authoritative token usage for a chat completion."""

    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> CompletionUsage:
        return cls(
            prompt_tokens=_int(value.get("prompt_tokens")),
            completion_tokens=_int(value.get("completion_tokens")),
            total_tokens=_int(value.get("total_tokens")),
            raw=dict(value),
        )

    @property
    def input_tokens(self) -> int:
        """Alias used by the usage endpoint."""

        return self.prompt_tokens

    @property
    def output_tokens(self) -> int:
        """Alias used by the usage endpoint."""

        return self.completion_tokens


@dataclass(frozen=True)
class ChatCompletionMessage:
    role: str
    content: str
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ChatCompletionMessage:
        return cls(
            role=_str(value.get("role"), "assistant"),
            content=_str(value.get("content")),
            raw=dict(value),
        )


@dataclass(frozen=True)
class ChatCompletionChoice:
    index: int
    message: ChatCompletionMessage
    finish_reason: str | None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ChatCompletionChoice:
        message = value.get("message")
        return cls(
            index=_int(value.get("index")),
            message=ChatCompletionMessage.from_dict(message if isinstance(message, Mapping) else {}),
            finish_reason=_opt_str(value.get("finish_reason")),
            raw=dict(value),
        )


@dataclass(frozen=True)
class ChatCompletion:
    id: str
    object: str
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: CompletionUsage | None
    meta: ResponseMeta | None = field(default=None, repr=False)
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], meta: ResponseMeta | None = None) -> ChatCompletion:
        usage = value.get("usage")
        return cls(
            id=_str(value.get("id")),
            object=_str(value.get("object"), "chat.completion"),
            created=_int(value.get("created")),
            model=_str(value.get("model")),
            choices=[
                ChatCompletionChoice.from_dict(item)
                for item in _list(value.get("choices"))
                if isinstance(item, Mapping)
            ],
            usage=CompletionUsage.from_dict(usage) if isinstance(usage, Mapping) else None,
            meta=meta,
            raw=dict(value),
        )

    @property
    def request_id(self) -> str | None:
        """Server execution id, from ``X-Request-Id`` or the response body."""

        if self.meta and self.meta.request_id:
            return self.meta.request_id
        return self.id or None

    @property
    def output_text(self) -> str:
        """Convenience concatenation of assistant text (never a usage source)."""

        return "".join(choice.message.content for choice in self.choices)


@dataclass(frozen=True)
class ChatCompletionDelta:
    role: str | None
    content: str | None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ChatCompletionDelta:
        return cls(
            role=_opt_str(value.get("role")),
            content=_opt_str(value.get("content")),
            raw=dict(value),
        )


@dataclass(frozen=True)
class ChatCompletionChunkChoice:
    index: int
    delta: ChatCompletionDelta
    finish_reason: str | None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ChatCompletionChunkChoice:
        delta = value.get("delta")
        return cls(
            index=_int(value.get("index")),
            delta=ChatCompletionDelta.from_dict(delta if isinstance(delta, Mapping) else {}),
            finish_reason=_opt_str(value.get("finish_reason")),
            raw=dict(value),
        )


@dataclass(frozen=True)
class ChatCompletionChunk:
    id: str
    object: str
    created: int
    model: str
    choices: list[ChatCompletionChunkChoice]
    usage: CompletionUsage | None = None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ChatCompletionChunk:
        usage = value.get("usage")
        return cls(
            id=_str(value.get("id")),
            object=_str(value.get("object"), "chat.completion.chunk"),
            created=_int(value.get("created")),
            model=_str(value.get("model")),
            choices=[
                ChatCompletionChunkChoice.from_dict(item)
                for item in _list(value.get("choices"))
                if isinstance(item, Mapping)
            ],
            usage=CompletionUsage.from_dict(usage) if isinstance(usage, Mapping) else None,
            raw=dict(value),
        )

    @property
    def output_text(self) -> str:
        return "".join(choice.delta.content or "" for choice in self.choices)


@dataclass(frozen=True)
class RequestState:
    """Server-authoritative state of an inference request."""

    id: str
    status: RequestStatus | str
    status_detail: str
    input_tokens: int | None
    output_tokens: int | None
    finish_reason: str | None
    dispatched_at: str | None
    first_token_at: str | None
    completed_at: str | None
    created_at: str | None
    meta: ResponseMeta | None = field(default=None, repr=False)
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], meta: ResponseMeta | None = None) -> RequestState:
        return cls(
            id=_str(value.get("id")),
            status=_str(value.get("status"), "requires_review"),
            status_detail=_str(value.get("status_detail")),
            input_tokens=_opt_int(value.get("input_tokens")),
            output_tokens=_opt_int(value.get("output_tokens")),
            finish_reason=_opt_str(value.get("finish_reason")),
            dispatched_at=_opt_str(value.get("dispatched_at")),
            first_token_at=_opt_str(value.get("first_token_at")),
            completed_at=_opt_str(value.get("completed_at")),
            created_at=_opt_str(value.get("created_at")),
            meta=meta,
            raw=dict(value),
        )


@dataclass(frozen=True)
class UsageSummary:
    requests: int
    input_tokens: int
    output_tokens: int
    measured: int
    errors: int
    completed: int
    cancelled: int
    infrastructure_failures: int
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> UsageSummary:
        return cls(
            requests=_int(value.get("requests")),
            input_tokens=_int(value.get("input_tokens")),
            output_tokens=_int(value.get("output_tokens")),
            measured=_int(value.get("measured")),
            errors=_int(value.get("errors")),
            completed=_int(value.get("completed")),
            cancelled=_int(value.get("cancelled")),
            infrastructure_failures=_int(value.get("infrastructure_failures")),
            raw=dict(value),
        )


@dataclass(frozen=True)
class MeteringModel:
    id: str
    name: str
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> MeteringModel:
        return cls(id=_str(value.get("id")), name=_str(value.get("name")), raw=dict(value))


@dataclass(frozen=True)
class MeteringUsage:
    input_tokens: int
    output_tokens: int
    total_tokens: int
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> MeteringUsage:
        return cls(
            input_tokens=_int(value.get("input_tokens")),
            output_tokens=_int(value.get("output_tokens")),
            total_tokens=_int(value.get("total_tokens")),
            raw=dict(value),
        )


@dataclass(frozen=True)
class MeteringPrice:
    currency: str
    input_per_million_tokens: str
    output_per_million_tokens: str
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> MeteringPrice:
        return cls(
            currency=_str(value.get("currency"), "USD"),
            input_per_million_tokens=_str(value.get("input_per_million_tokens")),
            output_per_million_tokens=_str(value.get("output_per_million_tokens")),
            raw=dict(value),
        )


@dataclass(frozen=True)
class MeteringEvidence:
    digest: str
    model_revision: str
    tokenizer_revision: str
    price_revision: str
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> MeteringEvidence:
        return cls(
            digest=_str(value.get("digest")),
            model_revision=_str(value.get("model_revision")),
            tokenizer_revision=_str(value.get("tokenizer_revision")),
            price_revision=_str(value.get("price_revision")),
            raw=dict(value),
        )


@dataclass(frozen=True)
class MeteringRecord:
    id: str
    execution_id: str
    model: MeteringModel
    usage: MeteringUsage
    finish_reason: str
    outcome: MeteringOutcome | str
    price: MeteringPrice | None
    evidence: MeteringEvidence
    created_at: str | None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> MeteringRecord:
        model = value.get("model")
        usage = value.get("usage")
        price = value.get("price")
        evidence = value.get("evidence")
        return cls(
            id=_str(value.get("id")),
            execution_id=_str(value.get("execution_id")),
            model=MeteringModel.from_dict(model if isinstance(model, Mapping) else {}),
            usage=MeteringUsage.from_dict(usage if isinstance(usage, Mapping) else {}),
            finish_reason=_str(value.get("finish_reason")),
            outcome=_str(value.get("outcome")),
            price=MeteringPrice.from_dict(price) if isinstance(price, Mapping) else None,
            evidence=MeteringEvidence.from_dict(evidence if isinstance(evidence, Mapping) else {}),
            created_at=_opt_str(value.get("created_at")),
            raw=dict(value),
        )


@dataclass(frozen=True)
class UsageList:
    object: str
    summary: UsageSummary
    data: list[MeteringRecord]
    meta: ResponseMeta | None = field(default=None, repr=False)
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], meta: ResponseMeta | None = None) -> UsageList:
        summary = value.get("summary")
        return cls(
            object=_str(value.get("object"), "list"),
            summary=UsageSummary.from_dict(summary if isinstance(summary, Mapping) else {}),
            data=[
                MeteringRecord.from_dict(item)
                for item in _list(value.get("data"))
                if isinstance(item, Mapping)
            ],
            meta=meta,
            raw=dict(value),
        )