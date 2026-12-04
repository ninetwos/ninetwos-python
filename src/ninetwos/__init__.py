"""NINETWO Python SDK (pre-release, provisional DE-01A contract).

Quick start::

    from ninetwos import Ninetwos

    with Ninetwos(api_key="ntw_...", base_url="https://api.ninetwos.com") as client:
        models = client.models.list()
        result = client.chat.completions.create(
            model="zuv-0.5",
            messages=[{"role": "user", "content": "Hello"}],
            max_completion_tokens=128,
        )
        print(result.output_text)

The public resource interfaces are provisional until DE-00A freezes the
qualified contract. Retry, idempotency, streaming and recovery semantics are
the stable core of this implementation.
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
    MeteringEvidence,
    MeteringModel,
    MeteringOutcome,
    MeteringPrice,
    MeteringRecord,
    MeteringUsage,
    Model,
    ModelList,
    ModelPricing,
    ReasoningEffort,
    RequestState,
    RequestStatus,
    ResponseMeta,
    Role,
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
    "ErrorDetail",
    "GatewayTimeoutError",
    "IdempotencyConflictError",
    "InsufficientFundsError",
    "InternalServerError",
    "MeteringEvidence",
    "MeteringModel",
    "MeteringOutcome",
    "MeteringPrice",
    "MeteringRecord",
    "MeteringUsage",
    # response types
    "Model",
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
    "ServiceUnavailableError",
    # streams
    "Stream",
    "StreamInterruptedError",
    "StreamOptions",
    "StreamProtocolError",
    "UnexpectedResponseError",
    "UnprocessableEntityError",
    "UsageList",
    "UsageSummary",
    "__version__",
]