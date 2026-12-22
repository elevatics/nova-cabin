"""The spoken-yes gate for Workspace actions, in fixed code.

``confirm(card)`` shows a confirm card, asks the question aloud and waits for the driver. It resolves only from
the driver's own voice reply (read by the same yes/no parser as "Drive there?") or the card's tap action
``workspace_confirm {answer: yes|no}``. Nothing from a model or a tool result reaches either entry point. Silence
for ``TIMEOUT_S`` seconds counts as no.

When Google then asks its own question (``input_required``), ``elicit`` answers it with the allow-once choice
only if its prompt names the same action; otherwise the prompt is shown on the card and the driver is asked again.
An ``*_ALWAYS`` choice is never selected.

Every decision and outcome is appended to ``workspace_audit.jsonl`` in the app data directory: action, service,
profile, ids, ok or fail. Bodies, titles and addresses are never written.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from pathlib import Path

from ..payment import drive_reply, normalise
from ..wallet import data_dir
from .mcp_http import InputRequired

log = logging.getLogger("google.gate")

TIMEOUT_S = 20.0
ACTION_KEY = "workspace_confirm"
AUDIT_NAME = "workspace_audit.jsonl"
_ALWAYS = re.compile(r"always|forever|all[_ ]?time|every ?time|remember|permanent", re.IGNORECASE)
_ONCE = re.compile(r"allow[_ ]?once|once|this[_ ]?time|just[_ ]?this|accept|^allow$|^yes$|^ok$", re.IGNORECASE)
_WORD = re.compile(r"[a-z0-9]+")
_LEAD_FILLER = re.compile(r"^(?:(?:uh+|um+|hmm+|well|so)\s+)+")
_CONFIRM_NO = re.compile(
    r"\b(?:no|nope|nah|cancel|stop|reject|decline|deny|abort|don'?t|do not|never ?mind|not now)\b"
)
_CONFIRM_YES = re.compile(
    r"\b(?:yes|yeah|yep|yup|ya|yah|ok|okay|sure|approve|approved|confirm|confirmed|allow|allow once|"
    r"do it|save it|create it|draft it|proceed|go ahead|please|absolutely|definitely|of course)\b"
)
_UNSAFE_ACTION_TOKENS = frozenset({"share", "delete", "trash", "send", "everyone", "public", "remove", "untrash"})
_SAME_ACTION_ALIASES = {
    "save_doc": ({"create", "file"}, {"create", "doc"}, {"create", "document"}, {"save", "drive"}),
    "create_file": ({"create", "file"}, {"create", "doc"}, {"create", "document"}, {"save", "drive"}),
    "draft_email": ({"create", "draft"}, {"draft", "email"}, {"draft", "gmail"}),
    "create_draft": ({"create", "draft"}, {"draft", "email"}, {"draft", "gmail"}),
}


def _tokens(s: str) -> set[str]:
    return set(_WORD.findall(s.lower().replace("_", " ")))


def parse_confirm_reply(text: str) -> bool | None:
    """Parse spoken yes/no confirmation text into True (yes), False (no), or None."""
    t = _LEAD_FILLER.sub("", normalise(str(text or ""))).strip()
    if not t:
        return None
    if _CONFIRM_NO.search(t):
        return False
    reply = drive_reply(t)
    if reply is not None:
        return reply == "yes"
    if _CONFIRM_YES.search(t):
        return True
    return None


class Gate:
    def __init__(self, engine, *, say=None, timeout: float = TIMEOUT_S, audit_path: Path | None = None) -> None:
        self.engine = engine
        self._say = say or self._engine_say
        self.timeout = timeout
        self._audit_path = audit_path
        self._pending: asyncio.Future | None = None
        self._lock = asyncio.Lock()
        intercepts = getattr(engine, "intercepts", None)
        if intercepts is not None:
            intercepts.insert(0, self.intercept)
        handlers = getattr(engine, "action_handlers", None)
        if handlers is not None:
            handlers[ACTION_KEY] = self.action

    def __repr__(self) -> str:
        return "Gate()"

    @property
    def is_pending(self) -> bool:
        return self._pending is not None and not self._pending.done()

    # ── the two entry points that can resolve a question ──
    def try_resolve_voice(self, text: str) -> bool:
        """Synchronously resolve an open confirm gate from the driver's spoken words."""
        fut = self._pending
        if fut is None or fut.done():
            return False
        ans = parse_confirm_reply(text)
        if ans is None:
            return False
        fut.set_result(ans)
        return True

    async def intercept(self, text: str) -> bool:
        """The driver's spoken words. True when they answered a pending question."""
        return self.try_resolve_voice(text)

    async def action(self, payload: dict) -> None:
        """The confirm card's Yes / No buttons."""
        fut = self._pending
        answer = (payload or {}).get("answer")
        if fut is None or fut.done() or answer not in ("yes", "no"):
            return
        fut.set_result(answer == "yes")

    # ── asking ──
    async def confirm(self, card: dict) -> bool:
        async with self._lock:
            return await self._ask(card, speak=True)

    async def _ask(self, card: dict, *, speak: bool) -> bool:
        loop = asyncio.get_running_loop()
        self._pending = fut = loop.create_future()
        shown = {"kind": "confirm", **card}
        self.engine.emit("card", shown)
        try:
            if speak:
                await self._say(self.question(card))
            try:
                return bool(await asyncio.wait_for(asyncio.shield(fut), self.timeout))
            except TimeoutError:
                return False
        finally:
            self._pending = None
            if not fut.done():
                fut.cancel()
            self.engine.emit("card", None)

    @staticmethod
    def question(card: dict) -> str:
        title = str(card.get("title") or "").strip()
        action = str(card.get("action") or "")
        target = str(card.get("target") or "")
        if action == "reply_email":
            return f"Send a reply to {target} now? Say yes or no."
        if action == "send_email":
            return f"Send '{title}' to {target} now? Say yes or no."
        if action == "save_doc":
            return f"Save to your Drive as '{title}'? Say yes or no."
        if action == "update_draft":
            return f"Update the saved draft '{title}' without sending it? Say yes or no."
        if action == "draft_email" and card.get("reply"):
            return f"Save a reply draft to {target} about '{title}' without sending? Say yes or no."
        if action == "draft_email":
            return f"Create a Gmail draft '{title}'{' to ' + target if target else ''}? Say yes or no."
        who = [str(a) for a in card.get("attendees") or ()]
        invite = (" with " + " and ".join([", ".join(who[:-1]), who[-1]] if len(who) > 1 else who)
                  + ". Google will email them an invite."
                  + (" Google will also notify the event's current guests." if card.get("notifies_guests") else "")
                  ) if who else ""
        if action == "create_event":
            return f"Add '{title}' to your calendar{' ' + target if target else ''}{invite or '?'} Say yes or no."
        if invite:
            return f"{title or action.replace('_', ' ').capitalize()}{invite} Say yes or no."
        return f"{title or action.replace('_', ' ').capitalize()}? Say yes or no."

    async def elicit(self, card: dict, ask: InputRequired) -> dict | None:
        """Answer Google's own question after the driver's yes. Returns ``inputResponses`` or None for no."""
        once = self.allow_once(ask)
        if once is None:                                             # only persistent choices: never answered
            return None
        if self.same_action(card, ask):
            return ask.responses(once)
        if not await self._ask({**card, "google_prompt": ask.message}, speak=True):
            return None
        return ask.responses(once)

    @staticmethod
    def allow_once(ask: InputRequired) -> str | None:
        """The choice meaning "allow this once". Never one that persists the permission."""
        safe = [c for c in ask.choices if not _ALWAYS.search(f"{c.value} {c.label}")]
        for c in safe:
            if re.search(r"allow[_ ]?once|once|this[_ ]?time", f"{c.value} {c.label}", re.IGNORECASE):
                return c.value
        for c in safe:
            if _ONCE.search(c.value.strip()) or _ONCE.search(c.label.strip()):
                return c.value
        return None if ask.choices else "ALLOW_ONCE"

    @staticmethod
    def same_action(card: dict, ask: InputRequired) -> bool:
        """The Google prompt refers to the tool or action the driver just approved."""
        words = _tokens(ask.message)
        if words & _UNSAFE_ACTION_TOKENS:
            return False
        tool = str(card.get("tool") or "")
        action = str(card.get("action") or "")
        names = [action, tool]
        for n in names:
            if n and _tokens(n) <= words:
                return True
        for key in (action.lower(), tool.lower()):
            for alias in _SAME_ACTION_ALIASES.get(key, ()):
                if alias <= words:
                    return True
        return False

    # ── audit ──
    def audit(self, action: str, service: str, profile: str, ok: bool, ids: dict | None = None) -> None:
        line = {"t": int(time.time()), "action": action, "service": service, "profile": profile, "ok": bool(ok),
                "ids": {k: str(v) for k, v in (ids or {}).items() if k in ("id", "threadId", "event_id", "file_id")}}
        path = self._audit_path or data_dir() / AUDIT_NAME
        try:
            fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as f:
                f.write(json.dumps(line) + "\n")
        except OSError:
            log.warning("workspace audit line could not be written")

    # ── speech ──
    async def say(self, text: str) -> None:
        """Speak one line the way the gate speaks its questions."""
        await self._say(text)

    async def _engine_say(self, text: str) -> None:
        eng = self.engine
        eng.emit("reply", text)
        try:
            q: asyncio.Queue = asyncio.Queue()
            q.put_nowait(text)
            q.put_nowait(None)
            await eng._speak_loop(q)
        except Exception:
            log.exception("could not speak")
        finally:
            if getattr(eng, "state", "") == "speaking":
                eng._set_state("idle", "")
