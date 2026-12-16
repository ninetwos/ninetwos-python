"""NineTwo's Python SDK.

Quick start::

    from ninetwos import Ninetwos

    with Ninetwos(api_key="ntw_...", base_url="https://api.ninetwos.com") as client:
        model = client.models.retrieve("your-model-id")
        max_output = model.recommended_max_completion_tokens
        if max_output is None:
            raise RuntimeError("The model did not advertise an output cap.")
        result = client.chat.completions.create(
            model=model.id,
            messages=[{"role": "user", "content": "Hello"}],
            max_completion_tokens=max_output,
        )
        print(result.output_text)

Model identity, reasoning identifiers, and limits come from ``GET /v1/models``.
There is no built-in model, reasoning-mode, context, or pricing fallback.
Retry, idempotency, streaming and recovery semantics are the stable core of
this implementation.
"""

from ._client import AsyncNinetwos, Ninetwos
from ._errors import (
    APIConnectionError,
    APIError,
    APIResponseError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadGatewayError,
    BadRequestError,
    ConflictError,
    ErrorDetail,
    GatewayTimeoutError,
    IdempotencyConflictError,
    InferenceUnavailableError,
    InsufficientFundsError,
    InternalServerError,
    NinetwosError,
    NotFoundError,
    OutcomeUnknownError,
    PaymentRequiredError,
    PermissionDeniedError,
    RateLimitError,
    RequestInProgressError,
    RequestTooLargeError,
    RequestValidationError,
    ServiceUnavailableError,
    StreamInterruptedError,
    StreamProtocolError,
    TerminalOutcomeError,
    UnexpectedResponseError,
    UnprocessableEntityError,
)
from ._retry import RetryPolicy
from ._streaming import AsyncStream, Stream
from ._transport import DEFAULT_BASE_URL, DEFAULT_TIMEOUT
from ._types import (
    Agent,
    AgentDetail,
    AgentExecution,
    AgentLibraryEntry,
    AgentList,
    AgentVersion,
    ChatCompletion,
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionDelta,
    ChatCompletionMessage,
    ChatCompletionRequest,
    ChatMessage,
    CompletionUsage,
    ContextWindowLimits,
    MaxOutputTokensLimits,
    MeteringEvidence,
    MeteringModel,
    MeteringOutcome,
    MeteringPrice,
    MeteringRecord,
    MeteringUsage,
    Model,
    ModelCapabilities,
    ModelContextProfile,
    ModelFeatures,
    ModelLimits,
    ModelList,
    ModelPricing,
    ReasoningEffort,
    RequestState,
    RequestStatus,
    ResponseMeta,
    Role,
    ServiceStatus,
    StreamOptions,
    UsageList,
    UsageSummary,
)
from ._validation import (
    MODEL_ID_PATTERN,
    REASONING_EFFORT_PATTERN,
    is_valid_model_id,
    is_valid_reasoning_effort,
    valid_reasoning_effort_identifier,
)
from ._version import PRE_RELEASE, __version__

__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_TIMEOUT",
    "MODEL_ID_PATTERN",
    "PRE_RELEASE",
    "REASONING_EFFORT_PATTERN",
    "APIConnectionError",
    "APIError",
    "APIResponseError",
    "APIStatusError",
    "APITimeoutError",
    "Agent",
    "AgentDetail",
    "AgentExecution",
    "AgentLibraryEntry",
    "AgentList",
    "AgentVersion",
    "AsyncNinetwos",
    "AsyncStream",
    "AuthenticationError",
    "BadGatewayError",
    "BadRequestError",
    "ChatCompletion",
    "ChatCompletionChoice",
    "ChatCompletionChunk",
    "ChatCompletionChunkChoice",
    "ChatCompletionDelta",
    "ChatCompletionMessage",
    "ChatCompletionRequest",
    # request types
    "ChatMessage",
    "CompletionUsage",
    "ConflictError",
    "ContextWindowLimits",
    "ErrorDetail",
    "GatewayTimeoutError",
    "IdempotencyConflictError",
    "InferenceUnavailableError",
    "InsufficientFundsError",
    "InternalServerError",
    "MaxOutputTokensLimits",
    "MeteringEvidence",
    "MeteringModel",
    "MeteringOutcome",
    "MeteringPrice",
    "MeteringRecord",
    "MeteringUsage",
    # response types
    "Model",
    "ModelCapabilities",
    "ModelContextProfile",
    "ModelFeatures",
    "ModelLimits",
    "ModelList",
    "ModelPricing",
    # clients
    "Ninetwos",
    # errors
    "NinetwosError",
    "NotFoundError",
    "OutcomeUnknownError",
    "PaymentRequiredError",
    "PermissionDeniedError",
    "RateLimitError",
    "ReasoningEffort",
    "RequestInProgressError",
    "RequestState",
    "RequestStatus",
    "RequestTooLargeError",
    "RequestValidationError",
    # identity / config
    "ResponseMeta",
    "RetryPolicy",
    "Role",
    "ServiceStatus",
    "ServiceUnavailableError",
    # streams
    "Stream",
    "StreamInterruptedError",
    "StreamOptions",
    "StreamProtocolError",
    "TerminalOutcomeError",
    "UnexpectedResponseError",
    "UnprocessableEntityError",
    "UsageList",
    "UsageSummary",
    "__version__",
    "is_valid_model_id",
    "is_valid_reasoning_effort",
    "valid_reasoning_effort_identifier",
]