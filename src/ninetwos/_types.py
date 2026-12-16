"""Typed request/response models for the NineTwo's public API.

Models preserve unknown server fields in ``raw`` so additive contract changes
do not discard data. They are deliberately independent of the transport
layer: contract updates can be made here and in the request canonicalizer
without touching the hand-qualified retry/recovery semantics.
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
ReasoningEffort = Literal["low", "medium", "high", "xhigh"]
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

    ``model`` and ``messages`` are required. Supply ``max_completion_tokens``
    (canonical) or ``max_tokens`` (compatibility alias); the canonical value
    wins when both are present. Unknown top-level fields are ignored by the
    gateway, while ``stream_options`` accepts only ``include_usage``.
    """

    model: Required[str]
    messages: Required[Sequence[ChatMessage]]
    max_completion_tokens: NotRequired[int]
    max_tokens: NotRequired[int]
    temperature: NotRequired[float]
    top_p: NotRequired[float]
    stop: NotRequired[Sequence[str]]
    reasoning_effort: NotRequired[ReasoningEffort]
    context_profile: NotRequired[str]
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


def _opt_bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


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
class ContextWindowLimits:
    profile: int | None
    serving: int | None
    effective: int | None

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ContextWindowLimits:
        return cls(
            profile=_opt_int(value.get("profile")),
            serving=_opt_int(value.get("serving")),
            effective=_opt_int(value.get("effective")),
        )


@dataclass(frozen=True)
class MaxOutputTokensLimits:
    profile: int | None
    serving: int | None
    effective: int | None
    recommended: int | None

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> MaxOutputTokensLimits:
        return cls(
            profile=_opt_int(value.get("profile")),
            serving=_opt_int(value.get("serving")),
            effective=_opt_int(value.get("effective")),
            recommended=_opt_int(value.get("recommended")),
        )


@dataclass(frozen=True)
class ModelLimits:
    context_window: ContextWindowLimits
    max_output_tokens: MaxOutputTokensLimits

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ModelLimits:
        context_window = value.get("context_window")
        max_output_tokens = value.get("max_output_tokens")
        return cls(
            context_window=ContextWindowLimits.from_dict(
                context_window if isinstance(context_window, Mapping) else {}
            ),
            max_output_tokens=MaxOutputTokensLimits.from_dict(
                max_output_tokens if isinstance(max_output_tokens, Mapping) else {}
            ),
        )


@dataclass(frozen=True)
class ModelFeatures:
    streaming: bool | None
    cancellation: bool | None
    execution_lookup: bool | None
    tool_calls: bool | None
    reasoning_effort: str | None

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ModelFeatures:
        return cls(
            streaming=_opt_bool(value.get("streaming")),
            cancellation=_opt_bool(value.get("cancellation")),
            execution_lookup=_opt_bool(value.get("execution_lookup")),
            tool_calls=_opt_bool(value.get("tool_calls")),
            reasoning_effort=_opt_str(value.get("reasoning_effort")),
        )


@dataclass(frozen=True)
class ModelCapabilities:
    """Versioned dynamic capability projection from ``GET /v1/models``."""

    version: str
    limits: ModelLimits
    features: ModelFeatures
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ModelCapabilities:
        limits = value.get("limits")
        features = value.get("features")
        return cls(
            version=_str(value.get("version")),
            limits=ModelLimits.from_dict(limits if isinstance(limits, Mapping) else {}),
            features=ModelFeatures.from_dict(features if isinstance(features, Mapping) else {}),
            raw=dict(value),
        )


@dataclass(frozen=True)
class ModelContextProfile:
    """A selectable context budget for one canonical model identity."""

    id: str
    display_name: str
    context_window: int
    max_output_tokens: int
    default: bool

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ModelContextProfile:
        return cls(
            id=_str(value.get("id")),
            display_name=_str(value.get("display_name"), _str(value.get("id"))),
            context_window=_int(value.get("context_window")),
            max_output_tokens=_int(value.get("max_output_tokens")),
            default=_opt_bool(value.get("default")) is True,
        )


@dataclass(frozen=True)
class Model:
    id: str
    object: str
    owned_by: str
    capabilities: ModelCapabilities | None = None
    pricing: ModelPricing | None = None
    context_profiles: tuple[ModelContextProfile, ...] = ()
    reasoning_efforts: tuple[str, ...] = ()
    default_reasoning_effort: str | None = None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Model:
        pricing = value.get("pricing")
        capabilities = value.get("capabilities")
        profiles = value.get("context_profiles")
        efforts = value.get("reasoning_efforts")
        return cls(
            id=_str(value.get("id")),
            object=_str(value.get("object"), "model"),
            owned_by=_str(value.get("owned_by")),
            capabilities=(
                ModelCapabilities.from_dict(capabilities)
                if isinstance(capabilities, Mapping)
                else None
            ),
            pricing=ModelPricing.from_dict(pricing) if isinstance(pricing, Mapping) else None,
            context_profiles=tuple(
                ModelContextProfile.from_dict(profile)
                for profile in _list(profiles)
                if isinstance(profile, Mapping)
            ),
            reasoning_efforts=tuple(
                effort for effort in _list(efforts) if isinstance(effort, str)
            ),
            default_reasoning_effort=_opt_str(value.get("default_reasoning_effort")),
            raw=dict(value),
        )

    @property
    def recommended_max_completion_tokens(self) -> int | None:
        """Dynamic safe output cap from discovery; never a protocol constant."""

        if self.capabilities is None:
            return None
        return self.capabilities.limits.max_output_tokens.recommended

    @property
    def effective_context_window(self) -> int | None:
        """Dynamic safe context window from discovery."""

        if self.capabilities is None:
            return None
        return self.capabilities.limits.context_window.effective

    @property
    def supports_streaming(self) -> bool | None:
        if self.capabilities is None:
            return None
        return self.capabilities.features.streaming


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
    content: str | None
    reasoning_content: str | None = None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ChatCompletionMessage:
        return cls(
            role=_str(value.get("role"), "assistant"),
            content=_opt_str(value.get("content")),
            reasoning_content=_opt_str(value.get("reasoning_content")),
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

        return "".join(choice.message.content or "" for choice in self.choices)


@dataclass(frozen=True)
class ChatCompletionDelta:
    role: str | None
    content: str | None
    reasoning_content: str | None = None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ChatCompletionDelta:
        return cls(
            role=_opt_str(value.get("role")),
            content=_opt_str(value.get("content")),
            reasoning_content=_opt_str(value.get("reasoning_content")),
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
class ServiceStatus:
    """Response from the metered ``GET /api/v1/status`` diagnostic probe."""

    service: str
    status: str
    meta: ResponseMeta | None = field(default=None, repr=False)
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any], meta: ResponseMeta | None = None) -> ServiceStatus:
        return cls(
            service=_str(value.get("service")),
            status=_str(value.get("status")),
            meta=meta,
            raw=dict(value),
        )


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