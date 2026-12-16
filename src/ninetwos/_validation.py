"""Structural validation for model-selected wire fields.

Reasoning modes and model ids are registry/model data, not consumer enums.
Only the wire-safe shape is checked here; ``GET /v1/models`` remains
authoritative for availability and per-model reasoning support. ``default`` is
reserved for UI state and is rejected on the wire.
"""

from __future__ import annotations

import re
from typing import Any

MODEL_ID_PATTERN = re.compile(r"[a-z0-9][a-z0-9._-]{0,99}")
# ``default`` is a UI-only selection: choosing Default omits reasoning_effort.
REASONING_EFFORT_PATTERN = re.compile(r"(?!default\Z)[a-z][a-z0-9_-]{0,63}")
RESERVED_REASONING_EFFORTS = frozenset({"default"})


def is_valid_model_id(value: Any) -> bool:
    """Return whether *value* has the registered model-id wire shape."""

    return isinstance(value, str) and MODEL_ID_PATTERN.fullmatch(value) is not None


def is_valid_reasoning_effort(value: Any) -> bool:
    """Return whether *value* is a wire-safe model-defined reasoning id.

    ``default`` is deliberately rejected: it is a UI selection that must be
    represented by omitting ``reasoning_effort`` from the request.
    """

    return (
        isinstance(value, str)
        and value not in RESERVED_REASONING_EFFORTS
        and REASONING_EFFORT_PATTERN.fullmatch(value) is not None
    )


# Alias matching the gateway's terminology for the same structural check.
valid_reasoning_effort_identifier = is_valid_reasoning_effort