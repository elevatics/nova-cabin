"""Guards on what leaves the device."""
from __future__ import annotations

import os

from .egress import bypass_pii_for_endpoint, is_local_url, is_loopback_host
from .pii import Redactor, coarse_coords
from .policy import (
    UNKNOWN_SENTINEL,
    ResponseObligations,
    TurnOutcomes,
    contains_unknown,
    normalize_unknowns,
)

_REDACTOR = Redactor(enabled=os.environ.get("PII_FILTER", "on").strip().lower() not in ("off", "0", "false", "no"))


def get_redactor() -> Redactor:
    """The engine session's redactor, shared so placeholders stay the same across turns and call sites."""
    return _REDACTOR


def pii_enabled(cfg) -> bool:
    """``PII_FILTER`` (default on); also applies the setting to the shared redactor."""
    on = cfg.get("PII_FILTER", "on").strip().lower() not in ("off", "0", "false", "no")
    _REDACTOR.enabled = on
    return on


__all__ = [
    "UNKNOWN_SENTINEL",
    "Redactor",
    "ResponseObligations",
    "TurnOutcomes",
    "bypass_pii_for_endpoint",
    "coarse_coords",
    "contains_unknown",
    "get_redactor",
    "is_local_url",
    "is_loopback_host",
    "normalize_unknowns",
    "pii_enabled",
]
