"""NineTwo's Python SDK.

Quick start::

    from ninetwos import Ninetwos

    with Ninetwos(api_key="ntw_...", base_url="https://api.ninetwos.com") as client:
        model = client.models.list().data[0]
        result = client.chat.completions.create(
            model=model.id,
            messages=[{"role": "user", "content": "Hello"}],
            max_completion_tokens=model.recommended_max_completion_tokens or 128,
        )
        print(result.output_text)

Model identity and limits come from ``GET /v1/models`` capabilities. Retry,
idempotency, streaming and recovery semantics are the stable core of this
implementation.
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
from ._version import PRE_RELEASE, __version__

__all__ = [
    "DEFAULT_BASE_URL",
    "DEFAULT_TIMEOUT",
    "PRE_RELEASE",
    "APIConnectionError",
    "APIError",
    "APIResponseError",
    "APIStatusError",
    "APITimeoutError",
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
]