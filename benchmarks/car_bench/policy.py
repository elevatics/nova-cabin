"""Policy loaded from an external JSON file; this repository embeds no rules of its own."""
from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

Effect = Callable[[dict, dict], dict]


@dataclass
class CarBenchPolicy:
    """Tool tiers, read-before-write requirements and post-write effects for one benchmark run."""

    tool_tiers: dict[str, str] = field(default_factory=dict)
    requires: dict[str, list[str]] = field(default_factory=dict)
    effects: dict[str, Effect] = field(default_factory=dict)

    def tier(self, tool: str) -> str:
        """Tier of ``tool``; a tool the policy does not list is T5 (never allowed)."""
        return self.tool_tiers.get(tool, "T5")


def _compile_effect(mapping: Mapping[str, str]) -> Effect:
    pairs = dict(mapping)

    def effect(args: dict, state: dict) -> dict:
        return {key: args[arg] for key, arg in pairs.items() if arg in args}

    return effect


_TIERS = frozenset(f"T{n}" for n in range(6))


def load_policy(path: Path) -> CarBenchPolicy:
    """Read ``{"tool_tiers": {...}, "requires": {...}, "effects": {tool: {state_key: arg_name}}}`` from ``path``."""
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top level must be an object")  # noqa: TRY004
    for tool, reads in data.get("requires", {}).items():
        if not isinstance(reads, list) or not all(isinstance(r, str) for r in reads):
            raise ValueError(f"{path}: requires for {tool!r} must be a list of strings")
    for tool, tier in data.get("tool_tiers", {}).items():
        if tier not in _TIERS:
            raise ValueError(f"{path}: tool {tool!r} has tier {tier!r}; expected one of T0..T5")
    return CarBenchPolicy(
        tool_tiers=dict(data.get("tool_tiers", {})),
        requires={tool: list(reads) for tool, reads in data.get("requires", {}).items()},
        effects={tool: _compile_effect(mapping) for tool, mapping in data.get("effects", {}).items()},
    )
