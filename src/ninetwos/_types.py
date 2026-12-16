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

Role = Literal["system", "user", "assistant", "tool"]
# Model-defined reasoning identifiers are open strings. Discovery advertises
# the supported values per model; the SDK validates only the wire-safe shape.
ReasoningEffort = str
RequestStatus = Literal[
    "queued",
    "processing",
    "completed",
    "failed",
    "cancelled",
    "requires_review",
]
MeteringOutcome = Literal["completed", "cancelled", "infrastructure_failure"]


class ChatContentPart(TypedDict, total=False):
    type: Required[str]
    text: str
    image_url: dict[str, str]


class ChatToolCall(TypedDict):
    id: str
    type: str
    function: dict[str, str]


class ChatMessage(TypedDict, total=False):
    """A message in the supported OpenAI-compatible subset, including tools."""

    role: Required[Role]
    content: Required[str | Sequence[ChatContentPart] | None]
    tool_calls: list[ChatToolCall]
    tool_call_id: str
    name: str


class ChatFunctionTool(TypedDict, total=False):
    type: Required[str]
    function: Required[dict[str, Any]]


class ChatResponseFormat(TypedDict, total=False):
    type: Required[str]
    json_schema: dict[str, Any]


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
    tools: NotRequired[Sequence[ChatFunctionTool]]
    tool_choice: NotRequired[Any]
    parallel_tool_calls: NotRequired[bool]
    response_format: NotRequired[ChatResponseFormat]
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
        currency = value.get("currency")
        input_price = value.get("input_per_million_tokens")
        output_price = value.get("output_per_million_tokens")
        if not all(isinstance(item, str) for item in (currency, input_price, output_price)):
            raise ValueError("pricing must contain currency and decimal price strings.")
        return cls(
            currency=currency,
            input_per_million_tokens=input_price,
            output_per_million_tokens=output_price,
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
    reasoning_efforts: tuple[str, ...] = ()
    default_reasoning_effort: str | None = None

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ModelCapabilities:
        limits = value.get("limits")
        features = value.get("features")
        efforts = value.get("reasoning_efforts")
        if efforts is not None and (
            not isinstance(efforts, list)
            or not all(isinstance(effort, str) for effort in efforts)
        ):
            raise ValueError("capabilities.reasoning_efforts must be an array of strings.")
        default_effort = value.get("default_reasoning_effort")
        if default_effort is not None and not isinstance(default_effort, str):
            raise ValueError("capabilities.default_reasoning_effort must be a string or null.")
        return cls(
            version=_str(value.get("version")),
            limits=ModelLimits.from_dict(limits if isinstance(limits, Mapping) else {}),
            features=ModelFeatures.from_dict(features if isinstance(features, Mapping) else {}),
            reasoning_efforts=tuple(efforts or ()),
            default_reasoning_effort=default_effort,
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
    qualification: str
    pricing: ModelPricing | None = None

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ModelContextProfile:
        context_window = _opt_int(value.get("context_window"))
        max_output_tokens = _opt_int(value.get("max_output_tokens"))
        display_name = value.get("display_name")
        if context_window is None or max_output_tokens is None:
            raise ValueError("context profile token limits must be integers.")
        if not isinstance(display_name, str):
            raise ValueError("context profile display_name must be a string.")
        pricing = value.get("pricing")
        qualification = value.get("qualification")
        if qualification not in ("unqualified", "qualified", "retired"):
            raise ValueError("context profile qualification must be unqualified, qualified or retired.")
        return cls(
            id=_str(value.get("id")),
            display_name=display_name,
            context_window=context_window,
            max_output_tokens=max_output_tokens,
            default=_opt_bool(value.get("default")) is True,
            qualification=qualification,
            pricing=ModelPricing.from_dict(pricing) if isinstance(pricing, Mapping) else None,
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
        capabilities_value = value.get("capabilities")
        capabilities = (
            ModelCapabilities.from_dict(capabilities_value)
            if isinstance(capabilities_value, Mapping)
            else None
        )
        profiles = value.get("context_profiles")
        efforts = value.get("reasoning_efforts")
        if efforts is not None and (
            not isinstance(efforts, list)
            or not all(isinstance(effort, str) for effort in efforts)
        ):
            raise ValueError("reasoning_efforts must be an array of strings.")
        default_effort = value.get("default_reasoning_effort")
        if default_effort is not None and not isinstance(default_effort, str):
            raise ValueError("default_reasoning_effort must be a string or null.")
        if efforts is None and capabilities is not None:
            resolved_efforts = capabilities.reasoning_efforts
        else:
            resolved_efforts = tuple(efforts or ())
        if "default_reasoning_effort" in value:
            resolved_default = default_effort
        elif capabilities is not None:
            resolved_default = capabilities.default_reasoning_effort
        else:
            resolved_default = None
        return cls(
            id=_str(value.get("id")),
            object=_str(value.get("object")),
            owned_by=_str(value.get("owned_by")),
            capabilities=capabilities,
            pricing=ModelPricing.from_dict(pricing) if isinstance(pricing, Mapping) else None,
            context_profiles=tuple(
                ModelContextProfile.from_dict(profile)
                for profile in _list(profiles)
                if isinstance(profile, Mapping)
            ),
            reasoning_efforts=tuple(resolved_efforts),
            default_reasoning_effort=resolved_default,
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

    @property
    def has_reasoning_control(self) -> bool:
        """Whether discovery advertises any reasoning mode for this model."""

        return len(self.reasoning_efforts) > 0

    def supports_reasoning_effort(self, effort: str) -> bool:
        """Check an effort against this model's authoritative discovery data."""

        return effort in self.reasoning_efforts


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
    tool_calls: tuple[ChatToolCall, ...] = ()
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> ChatCompletionMessage:
        calls = value.get("tool_calls")
        return cls(
            role=_str(value.get("role"), "assistant"),
            content=_opt_str(value.get("content")),
            reasoning_content=_opt_str(value.get("reasoning_content")),
            tool_calls=tuple(item for item in _list(calls) if isinstance(item, Mapping)),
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
            currency=_str(value.get("currency")),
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

@dataclass(frozen=True)
class Agent:
    """One immutable version of a shared Agent Core configuration."""

    id: str
    slug: str
    name: str
    description: str
    lifecycle: str
    version: int
    config: Mapping[str, Any]
    created_by: str
    created_at: str | None
    updated_at: str | None
    archived_at: str | None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> Agent:
        return cls(
            id=_str(value.get("id")),
            slug=_str(value.get("slug")),
            name=_str(value.get("name")),
            description=_str(value.get("description")),
            lifecycle=_str(value.get("lifecycle")),
            version=_int(value.get("version")),
            config=_mapping(value.get("config")),
            created_by=_str(value.get("createdBy")),
            created_at=_opt_str(value.get("createdAt")),
            updated_at=_opt_str(value.get("updatedAt")),
            archived_at=_opt_str(value.get("archivedAt")),
            raw=dict(value),
        )


@dataclass(frozen=True)
class AgentVersion:
    version: int
    created_by: str
    created_at: str | None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> AgentVersion:
        return cls(
            version=_int(value.get("version")),
            created_by=_str(value.get("createdBy")),
            created_at=_opt_str(value.get("createdAt")),
            raw=dict(value),
        )


@dataclass(frozen=True)
class AgentLibraryEntry:
    id: str
    version: int
    category: str
    purpose: str
    required_tools: list[str]
    inputs: list[str]
    outputs: list[str]
    documentation: str
    config: Mapping[str, Any]
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> AgentLibraryEntry:
        return cls(
            id=_str(value.get("id")),
            version=_int(value.get("version")),
            category=_str(value.get("category")),
            purpose=_str(value.get("purpose")),
            required_tools=[item for item in _list(value.get("requiredTools")) if isinstance(item, str)],
            inputs=[item for item in _list(value.get("inputs")) if isinstance(item, str)],
            outputs=[item for item in _list(value.get("outputs")) if isinstance(item, str)],
            documentation=_str(value.get("documentation")),
            config=_mapping(value.get("config")),
            raw=dict(value),
        )


@dataclass(frozen=True)
class AgentExecution:
    """A durable execution snapshot and its worker-reported outcome."""

    id: str
    agent_id: str | None
    agent_version: int | None
    library_id: str | None
    config: Mapping[str, Any]
    input: str
    status: str
    execution_location: str
    worker_ref: str | None
    model_provider: str | None
    model_id: str | None
    output: str
    error: str | None
    events: list[Any]
    artifacts: list[Any]
    usage: Mapping[str, Any]
    cost_usd: float | None
    requested_by: str
    mission_id: str | None
    monitor_id: str | None
    cancel_requested_at: str | None
    created_at: str | None
    updated_at: str | None
    started_at: str | None
    completed_at: str | None
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> AgentExecution:
        cost = value.get("costUsd")
        return cls(
            id=_str(value.get("id")),
            agent_id=_opt_str(value.get("agentId")),
            agent_version=_opt_int(value.get("agentVersion")),
            library_id=_opt_str(value.get("libraryId")),
            config=_mapping(value.get("config")),
            input=_str(value.get("input")),
            status=_str(value.get("status")),
            execution_location=_str(value.get("executionLocation")),
            worker_ref=_opt_str(value.get("workerRef")),
            model_provider=_opt_str(value.get("modelProvider")),
            model_id=_opt_str(value.get("modelId")),
            output=_str(value.get("output")),
            error=_opt_str(value.get("error")),
            events=_list(value.get("events")),
            artifacts=_list(value.get("artifacts")),
            usage=_mapping(value.get("usage")),
            cost_usd=float(cost) if isinstance(cost, (int, float)) and not isinstance(cost, bool) else None,
            requested_by=_str(value.get("requestedBy")),
            mission_id=_opt_str(value.get("missionId")),
            monitor_id=_opt_str(value.get("monitorId")),
            cancel_requested_at=_opt_str(value.get("cancelRequestedAt")),
            created_at=_opt_str(value.get("createdAt")),
            updated_at=_opt_str(value.get("updatedAt")),
            started_at=_opt_str(value.get("startedAt")),
            completed_at=_opt_str(value.get("completedAt")),
            raw=dict(value),
        )


@dataclass(frozen=True)
class AgentList:
    agents: list[Agent]
    executions: list[AgentExecution]
    library: list[AgentLibraryEntry]
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> AgentList:
        def entries(name: str) -> list[Mapping[str, Any]]:
            raw = _list(value.get(name))
            for index, item in enumerate(raw):
                if not isinstance(item, Mapping):
                    raise ValueError(f"{name}[{index}] must be an object.")
            return raw

        return cls(
            agents=[Agent.from_dict(item) for item in entries("agents")],
            executions=[AgentExecution.from_dict(item) for item in entries("executions")],
            library=[AgentLibraryEntry.from_dict(item) for item in entries("library")],
            raw=dict(value),
        )


@dataclass(frozen=True)
class AgentDetail:
    agent: Agent
    versions: list[AgentVersion]
    raw: Mapping[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> AgentDetail:
        agent = value.get("agent")
        return cls(
            agent=Agent.from_dict(agent if isinstance(agent, Mapping) else {}),
            versions=[
                AgentVersion.from_dict(item)
                for item in _list(value.get("versions"))
                if isinstance(item, Mapping)
            ],
            raw=dict(value),
        )
