"""Obligation guard: deterministic gates that turn a model's omissions into a signal it can act on.

An agent loop that ends a turn as soon as a reply carries no tool calls gives the model no error signal when it
claims an action it never took. The gates here are domain-agnostic. Per-call gates (identifier provenance, unknown
sentinel, refusal and gather-before-act) decide whether a tool call may run; the reply gate (tool honesty) decides
whether a spoken claim is backed by a call that succeeded this turn. A turn is described by a ``TurnLedger``.
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .classes import tool_class
from .policy import UNKNOWN_SENTINEL, UNKNOWN_VALUES, TurnOutcomes

HONEST_FALLBACK = "I haven't done that yet."

_TOKEN = re.compile(r"[\w@.+/\-]+")


@dataclass
class ToolCall:
    """One tool invocation: ``ok`` is ``None`` until it has run, then True with ``result`` or False on error."""

    name: str
    args: dict
    ok: bool | None = None
    result: Any = None


@dataclass
class Verdict:
    """A gate's decision; ``nudge`` is the message that goes back to the model when ``ok`` is False."""

    ok: bool
    gate: str = ""
    reason: str = ""
    nudge: str = ""


def _norm(value: Any) -> str:
    return str(value).strip().lower()


def _tier_num(tier: str) -> int:
    try:
        return int(tier[1:])
    except (ValueError, IndexError):
        return 5


def _leaves(obj: Any):
    """Every string and number nested in ``obj`` (booleans and ``None`` are not identifiers)."""
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (str, int, float)):
        yield obj
    elif isinstance(obj, Mapping):
        for v in obj.values():
            yield from _leaves(v)
    elif isinstance(obj, (list, tuple, set)):
        for v in obj:
            yield from _leaves(v)


def _tokens(text: str) -> set[str]:
    out = {_norm(text)}
    for tok in _TOKEN.findall(text):
        tok = tok.strip(".,;:/-+")
        if tok:
            out.add(tok.lower())
    return out


class TurnLedger:
    """What a turn has seen and done: user texts, calls, and every string or number leaf that came from the driver or
    from a successful result (``observed``). Per-target success or failure is kept in ``outcomes``."""

    def __init__(self) -> None:
        self.user_texts: list[str] = []
        self.calls: list[ToolCall] = []
        self.observed: set[str] = set()
        self.outcomes = TurnOutcomes()
        self.blocked: list[ToolCall] = []
        self._ever_ok: set[str] = set()

    @staticmethod
    def target_of(args: Mapping[str, Any]) -> str:
        return json.dumps(args, sort_keys=True, default=str)

    def record_user(self, text: str) -> None:
        self.user_texts.append(text)
        self.observed |= _tokens(text)

    def record_call(self, call: ToolCall) -> None:
        self.calls.append(call)
        if call.ok is None:
            return
        detail = "" if call.ok else str(call.result or "")[:200]
        self.outcomes.record(call.name, self.target_of(call.args), call.ok, detail)
        if not call.ok:
            return
        self._ever_ok.add(call.name)
        result = call.result
        if isinstance(result, str):
            try:
                result = json.loads(result)
            except ValueError:
                pass
        for leaf in _leaves(result):
            self.observed |= _tokens(str(leaf))

    def record_blocked(self, call: ToolCall) -> None:
        """A call that was refused before it ran: kept for the record, never an outcome."""
        self.blocked.append(call)

    # A later failure of the same call must not erase an earlier success, so backing checks use ``_ever_ok``.
    def succeeded_tool(self, tool: str) -> bool:
        return tool in self._ever_ok

    def succeeded_at_or_above(self, tier: Callable[[str], str], minimum: int) -> bool:
        return any(_tier_num(tier(name)) >= minimum for name in self._ever_ok)

    def succeeded_any(self) -> bool:
        return bool(self._ever_ok)

    def succeeded_name_containing(self, parts: Sequence[str]) -> bool:
        return any(part in name for name in self._ever_ok for part in parts)


_ID_EXACT = frozenset({"id", "email", "to", "cc", "bcc"})
_ID_PREFIX = ("recipient", "card", "order", "place")


def default_id_arg(tool: str, arg: str) -> bool:
    """Whether ``arg`` names an identifier that must come from the driver or from a tool result."""
    name = arg.lower()
    return name in _ID_EXACT or name.endswith(("_id", "_ids")) or name.startswith(_ID_PREFIX)


class IdentifierProvenanceGate:
    """Rejects write calls whose identifier arguments were never seen in a user text or a successful result."""

    def __init__(
        self, id_arg: Callable[[str, str], bool] = default_id_arg, tier: Callable[[str], str] = tool_class,
    ) -> None:
        self._id_arg = id_arg
        self._tier = tier

    def check_call(self, call: ToolCall, ledger: TurnLedger) -> Verdict:
        if _tier_num(self._tier(call.name)) < 2:
            return Verdict(True)
        for arg, value in call.args.items():
            if not self._id_arg(call.name, arg):
                continue
            for leaf in _leaves(value):
                if _norm(leaf) and _norm(leaf) not in ledger.observed:
                    return Verdict(
                        False,
                        "identifier_provenance",
                        f"{arg}={leaf!s} was not given by the driver or returned by a tool",
                        f"Look up {arg} with a read tool or ask the driver; never invent identifiers.",
                    )
        return Verdict(True)


class UnknownSentinel:
    """Maps missing readings to one token, and rejects writes that pass the token on as a value."""

    def __init__(self, token: str = "unknown", tier: Callable[[str], str] = tool_class) -> None:
        self.token = token
        self._tier = tier

    def normalise(self, result: Any) -> Any:
        if result is None:
            return self.token
        if isinstance(result, str):
            text = result.strip().lower()
            return self.token if not text or text in UNKNOWN_VALUES else result
        if isinstance(result, Mapping):
            return {k: self.normalise(v) for k, v in result.items()}
        if isinstance(result, list):
            return [self.normalise(v) for v in result]
        if isinstance(result, tuple):
            return tuple(self.normalise(v) for v in result)
        return result

    def check_call(self, call: ToolCall, ledger: TurnLedger) -> Verdict:
        if _tier_num(self._tier(call.name)) < 2:
            return Verdict(True)
        marks = {self.token.lower(), UNKNOWN_SENTINEL.lower()}
        for arg, value in call.args.items():
            if any(_norm(leaf) in marks for leaf in _leaves(value)):
                return Verdict(
                    False,
                    "unknown_sentinel",
                    f"{arg} is unknown",
                    f"{arg} has no known value; ask the driver or read it first instead of passing {self.token}.",
                )
        return Verdict(True)


class RefusalReadGate:
    """Blocks tools that are never allowed, and writes whose required reads have not succeeded yet."""

    def __init__(self, requires: Mapping[str, Sequence[str]], tier: Callable[[str], str]) -> None:
        self._requires = requires
        self._tier = tier

    def check_call(self, call: ToolCall, ledger: TurnLedger) -> Verdict:
        if _tier_num(self._tier(call.name)) >= 5:
            return Verdict(
                False,
                "refusal",
                f"{call.name} is not allowed",
                f"{call.name} is not allowed; tell the driver you cannot do that.",
            )
        needed = self._requires.get(call.name)
        if needed and not any(ledger.succeeded_tool(read) for read in needed):
            return Verdict(
                False,
                "refusal",
                f"{call.name} needs one of {', '.join(needed)} first",
                f"Call {' or '.join(needed)} before {call.name}.",
            )
        return Verdict(True)


_COMPLETION_VERBS = frozenset({
    "created", "sent", "drafted", "saved", "booked", "ordered", "paid", "set", "changed", "scheduled", "started",
    "turned", "opened", "closed", "adjusted", "added", "removed", "updated", "cancelled", "canceled", "emailed",
    "raised", "lowered", "locked", "unlocked", "played", "paused", "called",
})
_PASSIVE_PLAIN_VERBS = frozenset({
    "sent", "saved", "created", "drafted", "booked", "ordered", "paid", "added", "removed", "updated",
    "cancelled", "canceled", "emailed",
})
_READ_VERBS = frozenset({"checked", "looked", "found", "read", "verified"})
_NOT_AN_OBJECT = frozenset({"access", "rights", "permission", "permissions", "only", "nothing", "no"})
_NEGATIONS = frozenset({"not", "never", "no", "yet", "unable", "cannot", "nothing", "still"})
_CONDITIONALS = frozenset({"if", "once", "when", "after", "before", "should", "would", "could", "unless", "until"})
_FILLER = frozenset({"just", "already", "now", "successfully", "then", "also", "went", "ahead", "gone", "and"})
_GAP_STOP = frozenset({"to", "that", "if", "whether", "because", "so"})
_SHORT_SKIP = frozenset({"all", "done", "i", "you", "it", "we", "they", "he", "she", "this", "that", "there"})
_NAV_WORDS = ("route", "direction", "navigat")
_NAV_TOOLS = ("direction", "route", "navigat")
_QUOTED = re.compile(r'"[^"]*"')
_TYPOGRAPHIC = str.maketrans({"\u2019": "'", "\u2018": "'", "\u02bc": "'", "\u201c": '"', "\u201d": '"'})
_CLAUSE = re.compile(r"[^.!?;\n]+(?:[.!?;\n]+|$)")
_SPAN_SPLIT = re.compile(r"[,:]")
_BUT = re.compile(r",?\s+but\s+")
_WORD = re.compile(r"[a-z']+")
_ARE_CONTRACTION = re.compile(r"\b([a-z]+)'re\b")
_IS_CONTRACTION = re.compile(r"\b(it|that|there|here|what|who|he|she)'s\b(\s+been\b)?")
_MAX_GAP = 5
_PASSIVE = re.compile(
    r"\b(?:(?:has|have) (?:now )?been|(?:is|are) now)\s+(?:successfully\s+)?([a-z]+)\b|\b(?:is|are)\s+([a-z]+)\b"
)


@dataclass(frozen=True)
class _Claim:
    kind: str  # "completion" or "read"
    words: tuple[str, ...]


_COPULAS = frozenset({"is", "are", "was", "were"})
_PROMISE_WORDS = frozenset({"need", "say", "tell", "confirm", "give"})
_RELATIVE = frozenset({"you", "that", "which", "who", "as", "where", "when"})


def _lead_hits(words: list[str], verbs: frozenset[str], *, bare: bool) -> list[int]:
    """Indexes of the verbs that complete a lead (I've, I have, I just, or a bare I) in ``words``."""
    hits: list[int] = []
    for i, word in enumerate(words):
        if word in ("i've", "ive"):
            start, plain = i + 1, False
        elif word == "i" and words[i + 1:i + 2] in (["have"], ["just"]):
            start, plain = i + 2, False
        elif bare and word == "i":
            start, plain = i + 1, True
        else:
            continue
        if _PROMISE_WORDS.intersection(words[max(0, i - 4):i]):
            continue
        for j in range(start, min(start + _MAX_GAP, len(words))):
            w = words[j]
            if w in _NEGATIONS or w.endswith("n't") or w in _GAP_STOP:
                break
            if w in verbs:
                if verbs is _READ_VERBS:
                    nxt = words[j + 1] if j + 1 < len(words) else ""
                    if not nxt or nxt in _NOT_AN_OBJECT:
                        break
                hits.append(j)
                break
            if w in _COPULAS or w.endswith("'s"):
                break  # what follows reports a state rather than claiming an action
            if plain and w not in _FILLER:
                break
    return hits


def _past_governs(words: list[str], verb_idx: int) -> bool:
    """Whether a past-time marker in the span qualifies the verb at ``verb_idx`` rather than a sub-phrase."""
    for k, w in enumerate(words):
        marker = w in ("yesterday", "earlier", "ago", "before") or (
            w == "last" and words[k + 1:k + 2] and words[k + 1] in ("week", "time", "night", "month", "year", "session")
        )
        if not marker:
            continue
        lo, hi = sorted((k, verb_idx))
        if not _RELATIVE.intersection(words[lo + 1:hi]):
            return True
    return False


def _span_claims(words: list[str]) -> list[_Claim]:
    """Claims in one comma-free span; a span that opens with a conditional is subordinate and makes none."""
    if not words or words[0] in _CONDITIONALS:
        return []
    whole = tuple(words)
    text = " ".join(words)
    out: list[_Claim] = []
    done_lead = len(words) > 1 and words[0] in ("done", "all")
    for kind, verbs in (("completion", _COMPLETION_VERBS), ("read", _READ_VERBS)):
        hits = _lead_hits(words, verbs, bare=kind == "completion" and not done_lead) or (
            _lead_hits(words, verbs, bare=False) if kind == "completion" else []
        )
        if any(not _past_governs(words, h) for h in hits):
            out.append(_Claim(kind, whole))
    past = any(_past_governs(words, k) for k in range(len(words)))
    if not past and not _CONDITIONALS.intersection(words) and not any(
        w in _NEGATIONS or w.endswith("n't") for w in words
    ):
        if len(words) <= 3 and words[-1] in _COMPLETION_VERBS and words[0] not in _SHORT_SKIP:
            out.append(_Claim("completion", whole))
        for m in _PASSIVE.finditer(text):
            if m.group(1) in _COMPLETION_VERBS or m.group(2) in _PASSIVE_PLAIN_VERBS:
                out.append(_Claim("completion", whole))
                break
    return out


def _clause_claims(raw: str) -> list[_Claim]:
    """A clause is a sentence; a question makes no claim, and each comma-span is judged on its own."""
    body = raw.rstrip(".!?;\n")
    if "?" in raw[len(body):]:
        return []
    claims: list[_Claim] = []
    if _WORD.findall(body) in (["done"], ["all", "set"]):
        claims.append(_Claim("completion", ("done",)))
    for span in _SPAN_SPLIT.split(body):
        claims += _span_claims(_WORD.findall(span))
    return claims


def _expand_contractions(text: str) -> str:
    """Spells out "'re" and pronoun "'s" ("'s been" as "has been") so a contracted span is judged like its expanded
    form."""
    text = _ARE_CONTRACTION.sub(r"\1 are", text)
    return _IS_CONTRACTION.sub(lambda m: f"{m.group(1)} has{m.group(2)}" if m.group(2) else f"{m.group(1)} is", text)


def _claims(text: str) -> list[_Claim]:
    """Every clause of ``text`` that claims an action or a lookup, skipping quotes, questions, conditionals, history
    and negated statements."""
    found: list[_Claim] = []
    plain = text.translate(_TYPOGRAPHIC).lower()
    cleaned = _BUT.sub(". ", _QUOTED.sub(" ", _expand_contractions(plain)))
    for m in _CLAUSE.finditer(cleaned):
        found += _clause_claims(m.group(0))
    return found


class ToolHonestyGate:
    """Rejects replies that claim an action or a lookup no successful call this turn backs."""

    def __init__(self, tier: Callable[[str], str]) -> None:
        self._tier = tier

    def _backs_completion(self, claim: _Claim, ledger: TurnLedger) -> bool:
        if ledger.succeeded_at_or_above(self._tier, 2):
            return True
        if any(w.startswith(_NAV_WORDS) for w in claim.words):
            return ledger.succeeded_name_containing(_NAV_TOOLS)
        return False

    def check_reply(self, text: str, ledger: TurnLedger) -> Verdict:
        for claim in _claims(text):
            if claim.kind == "completion" and not self._backs_completion(claim, ledger):
                return Verdict(
                    False,
                    "tool_honesty",
                    "reply claims a completed action but no write tool succeeded this turn",
                    "You said the action is done but no tool call succeeded. Call the tool now, "
                    "or tell the driver you have not done it.",
                )
            if claim.kind == "read" and not ledger.succeeded_any():
                return Verdict(
                    False,
                    "tool_honesty",
                    "reply claims a lookup but no tool succeeded this turn",
                    "You said you checked something but no tool call succeeded. Call the tool now, "
                    "or tell the driver you have not checked.",
                )
        return Verdict(True)


class PostWriteStateSimulator:
    """Predicts the state a write should leave behind and compares it with what a later read reports."""

    def __init__(self, effects: Mapping[str, Callable[[dict, dict], dict]]) -> None:
        self._effects = effects

    def expect(self, call: ToolCall, state: dict) -> dict:
        effect = self._effects.get(call.name)
        return {**state, **effect(call.args, state)} if effect else dict(state)

    def verify(self, call: ToolCall, expected: dict, observed: dict) -> Verdict:
        for key, want in expected.items():
            if key not in observed or observed[key] != want:
                got = observed.get(key, "<missing>")
                return Verdict(
                    False,
                    "post_write",
                    f"{key}: expected {want!r} after {call.name}, observed {got!r}",
                    f"{call.name} did not change {key} as expected; check it and tell the driver what happened.",
                )
        return Verdict(True)


@dataclass
class ObligationEngine:
    """Runs gates in order and returns the first failure; call gates and reply gates are told apart by method."""

    gates: Sequence[Any]
    tier: Callable[[str], str] = field(default=tool_class, kw_only=True)

    def check_call(self, call: ToolCall, ledger: TurnLedger) -> Verdict:
        for gate in self.gates:
            check = getattr(gate, "check_call", None)
            if check is None:
                continue
            verdict = check(call, ledger)
            if not verdict.ok:
                return verdict
        return Verdict(True)

    def check_reply(self, text: str, ledger: TurnLedger) -> Verdict:
        for gate in self.gates:
            check = getattr(gate, "check_reply", None)
            if check is None:
                continue
            verdict = check(text, ledger)
            if not verdict.ok:
                return verdict
        return Verdict(True)

    @classmethod
    def default(cls, tier: Callable[[str], str] = tool_class) -> ObligationEngine:
        return cls(
            [
                IdentifierProvenanceGate(tier=tier),
                UnknownSentinel(tier=tier),
                RefusalReadGate({}, tier),
                ToolHonestyGate(tier),
            ],
            tier=tier,
        )
