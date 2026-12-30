import logging
import math
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

from atlas_ai import config
from atlas_ai.errors import AtlasError
from atlas_ai.observability import RequestContext

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = config.RETRY_MAX_ATTEMPTS
    base_delay: float = config.RETRY_BASE_DELAY
    max_delay: float = config.RETRY_MAX_DELAY

    # Whether the operation can be safely be repeated
    safe_to_retry: bool = True


def calculate_retry_delay(
    error: AtlasError,
    policy: RetryPolicy,
    attempt: int
) -> float:
    """Calculate the delay before the next retry."""
    if error.retry_after is not None:
        return error.retry_after

    exponential_delay = policy.base_delay * (2 ** (attempt - 1))

    return random.uniform(
        0,
        min(exponential_delay, policy.max_delay)
    )


def retry(
    operation: Callable[[], Any],
    *,
    policy: RetryPolicy | None = None,
    request_context: RequestContext | None = None,
) -> Any:
    if policy is None:
        policy = RetryPolicy()

    for attempt in range(1, policy.max_attempts + 1):
        try:
            return operation()

        except AtlasError as exc:
            logger.warning(
                "LLM request attempt failed | interaction_id=%s "
                "request_id=%s attempt=%d max_attempts=%d error_type=%s",
                request_context.interaction_id if request_context else None,
                request_context.request_id if request_context else None,
                attempt,
                policy.max_attempts,
                type(exc).__name__
            )

            if not exc.retryable:
                logger.error("Error is not retryable. Aborting.")
                raise

            if attempt == policy.max_attempts:
                logger.error("Maximum retry attempts reached.")
                raise

            # Only retry operations that are safe to retry
            if not policy.safe_to_retry:
                logger.warning("Operation is not safe to retry. Aborting.")
                raise

            wait_time = calculate_retry_delay(exc, policy, attempt)
            logger.warning("Waiting ~%.2f seconds...", wait_time)

            time.sleep(wait_time)


def _parse_retry_after(value: str | None) -> float | None:
    """Parse Retry-After into a non-negative delay in seconds."""
    if value is None:
        return None

    try:
        delay = float(value)

    except ValueError:
        try:
            retry_at = parsedate_to_datetime(value)

            if retry_at.tzinfo is None:
                retry_at = retry_at.replace(tzinfo=UTC)

            delay = (
                retry_at - datetime.now(UTC)
            ).total_seconds()
        except (TypeError, ValueError, OverflowError):
            return None

    if not math.isfinite(delay) or delay < 0:
        return None

    return delay
