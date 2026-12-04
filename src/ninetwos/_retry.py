"""Retry classification.

The rule is deliberately conservative for paid POST requests:

* Failures known to happen before dispatch (connect/pool timeouts, explicit
  pre-dispatch refusals, rate limiting) may be retried with the *same*
  idempotency key and canonical bytes.
* Ambiguous failures after dispatch are never blindly re-executed. They are
  handed to the recovery path, which uses the server's idempotent replay and
  authoritative request-status endpoint.
* Established streams are never restarted. A retry could duplicate side
  effects and cannot reconstruct the original byte stream.
"""

from __future__ import annotations

import email.utils
import random
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum

import httpx

# DE-00A retry classes that permit retrying the same key/payload. These are
# pre-dispatch refusals or conditions where the gateway explicitly retains
# the reservation for a same-key retry. A same-key retry is always safe:
# the gateway either resumes, replays, or reports the current state.
PRE_DISPATCH_RETRY_CODES = frozenset(
    {
        "model_unavailable",
        "serving_unavailable",
        "tokenizer_unavailable",
        "streaming_unavailable",
        "capacity_exhausted",
        "completed_evidence_unavailable",
        "reservation_unconfirmed",
        "service_unavailable",
    }
)

# 503 codes that require caller/operator action rather than an automatic
# retry. inference_unavailable is a definite pre-dispatch refusal whose
# reservation was released; the same key is terminal (use a new key for a
# genuinely new logical request).
NON_RETRYABLE_503_CODES = frozenset(
    {
        "capability_denied",
        "model_not_authorized",
        "serving_revision_mismatch",
        "inference_unavailable",
    }
)


class RetryDecision(str, Enum):
    NONE = "none"
    RETRY = "retry"
    RECOVER = "recover"
    DUPLICATE = "duplicate"


@dataclass(frozen=True)
class RetryPolicy:
    max_retries: int = 2
    base_delay: float = 0.25
    max_delay: float = 8.0
    jitter: bool = True
    respect_retry_after: bool = True
    max_retry_after: float = 60.0

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ValueError("max_retries must be >= 0")
        if self.base_delay < 0 or self.max_delay < 0 or self.max_retry_after < 0:
            raise ValueError("retry delays must be >= 0")

    def backoff(self, retry_number: int) -> float:
        """Delay before retry number ``retry_number`` (1-based)."""

        if self.base_delay == 0:
            return 0.0
        delay = min(self.max_delay, self.base_delay * (2 ** max(0, retry_number - 1)))
        if self.jitter:
            delay = random.uniform(0, delay)
        return delay


def parse_retry_after(headers: Mapping[str, str], *, now: datetime | None = None) -> float | None:
    value = headers.get("retry-after")
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        parsed = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if parsed is None:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    reference = now or datetime.now(timezone.utc)
    return max(0.0, (parsed - reference).total_seconds())


def classify_exception(exc: BaseException, *, method: str, stream: bool) -> RetryDecision:
    """Classify an httpx transport exception.

    ``method`` is the HTTP verb. Safe methods are always retryable because
    they do not create work. For POST, only failures that cannot have reached
    the application are blindly retried.
    """

    safe_method = method.upper() in ("GET", "HEAD", "OPTIONS")
    if isinstance(exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)):
        return RetryDecision.RETRY
    if isinstance(exc, (httpx.ReadTimeout, httpx.WriteTimeout, httpx.ReadError, httpx.WriteError,
                        httpx.RemoteProtocolError, httpx.TimeoutException)):
        if safe_method:
            return RetryDecision.RETRY
        # The request may already be executing. The caller must use the
        # recovery path (or, for streams, status lookup only); never blindly
        # re-dispatch.
        return RetryDecision.RECOVER
    return RetryDecision.NONE


def classify_status(
    status_code: int,
    *,
    code: str | None,
    method: str,
    stream: bool,
) -> RetryDecision:
    """Classify an HTTP error response."""

    safe_method = method.upper() in ("GET", "HEAD", "OPTIONS")
    if safe_method:
        if status_code in (408, 429) or status_code in (500, 502, 503, 504):
            return RetryDecision.RETRY
        return RetryDecision.NONE

    if status_code == 429:
        # Rate/concurrency limits are explicit pre-dispatch refusals.
        return RetryDecision.RETRY
    if status_code == 409:
        # In-progress/processing duplicates are retryable with the SAME key
        # after a delay. idempotency_conflict and terminal_outcome are not
        # retried: the former never dispatches, the latter requires a new key.
        if code in ("execution_in_progress", "execution_already_processing"):
            return RetryDecision.RETRY
        return RetryDecision.NONE
    if status_code == 408:
        return RetryDecision.RECOVER
    if status_code in (500, 502, 504):
        return RetryDecision.RECOVER
    if status_code == 503:
        if code in NON_RETRYABLE_503_CODES:
            return RetryDecision.NONE
        if code in PRE_DISPATCH_RETRY_CODES:
            return RetryDecision.RETRY
        # Includes inference_outcome_unknown and unrecognized 503s: the
        # request may have reached dispatch, so never blind-retry.
        return RetryDecision.RECOVER
    return RetryDecision.NONE


def sleep_for_retry(policy: RetryPolicy, retry_number: int, retry_after: float | None) -> None:
    delay = policy.backoff(retry_number)
    if retry_after is not None and policy.respect_retry_after:
        delay = min(max(delay, retry_after), policy.max_retry_after)
    if delay > 0:
        time.sleep(delay)