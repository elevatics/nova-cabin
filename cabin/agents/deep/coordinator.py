"""Parallel Deep Agents Coordinator registered on Pipecat AgentJobs as ``agent_deep``."""
from __future__ import annotations

import asyncio
import logging
import re
from typing import Any

from ...orchestration import ElicitationBroker, ElicitationRequest, resolve_active_pid
from ..base import Agent, AgentRequest
from . import available
from .harness import NovaDeepHarness
from .ui_adapter import AgentUIAdapter

log = logging.getLogger("agents.deep.coordinator")
_URL_RE = re.compile(r"https?://[^\s)\]>\"']+")


def _text_to_brief(query: str, text: str) -> dict[str, Any]:
    """Parse coordinator markdown/plain report into a structured brief dict for BriefWorkspace & Google Docs."""
    title = " ".join(str(query or "").split())[:80] or "Deep Research"
    body = str(text or "").strip()
    seen_urls: dict[str, dict[str, str]] = {}
    for u in _URL_RE.findall(body):
        cleaned = u.rstrip(".,;:")
        if cleaned:
            seen_urls.setdefault(cleaned, {"title": cleaned, "url": cleaned})

    sections: list[dict[str, Any]] = []
    heading = "Findings"
    bullets: list[str] = []
    paragraphs: list[str] = []
    for raw_line in body.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            if bullets:
                claims = [{"text": b, "status": "single_source", "sources": []} for b in bullets]
                sections.append({"heading": heading, "bullets": bullets, "claims": claims, "confidence": "medium"})
                bullets = []
            heading = line.lstrip("#").strip()[:80] or "Findings"
        elif line.startswith(("- ", "* ")) or re.match(r"^\d+\.\s+", line):
            bullet = re.sub(r"^(?:[-*]|\d+\.)\s+", "", line).strip()
            if bullet:
                bullets.append(bullet)
        else:
            paragraphs.append(line)
    if bullets:
        claims = [{"text": b, "status": "single_source", "sources": []} for b in bullets]
        sections.append({"heading": heading, "bullets": bullets, "claims": claims, "confidence": "medium"})

    overview = " ".join(paragraphs[:2]).strip() or " ".join(body.split())[:320]
    if not sections and overview:
        sections.append({
            "heading": "Summary",
            "bullets": [overview],
            "claims": [{"text": overview, "status": "single_source", "sources": list(seen_urls.values())[:2]}],
            "confidence": "medium",
        })
    return {
        "title": title,
        "overview": overview,
        "spoken": overview[:320],
        "sections": sections,
        "talking_points": [overview] if overview else [],
        "questions_to_ask": [],
        "sources": list(seen_urls.values()),
        "not_covered": [],
    }


class DeepCoordinatorAgent(Agent):
    """Runs multi-step, cross-domain, or research requests via ``NovaDeepHarness``."""

    description = (
        "Deep coordinator agent for multi-step cross-domain tasks combining vehicle controls, Mapbox navigation, "
        "shopping/cart supervision, Google Workspace writes/deep analysis, and deep web research (for single-turn "
        "reading of Gmail inbox, Calendar, Drive, or Tasks use the direct foreground read tools first). "
        "Runs in parallel in the background and returns status 'started'."
    )

    def __init__(self, engine, harness: NovaDeepHarness | None = None) -> None:
        super().__init__("deep", engine)
        self._harness = harness
        self._pending: dict[str, tuple[Any, Any, Any, asyncio.Future, AgentUIAdapter]] = {}
        self._steer_queues: dict[str, asyncio.Queue[str]] = {}
        self._dialogue_cursor: dict[str, int] = {}

    def steer(self, job_id: str, instruction: str) -> bool:
        """Queue a mid-run steering instruction synchronously for an active deep job."""
        q = self._steer_queues.get(job_id)
        clean = str(instruction or "").strip()
        if q is None or not clean:
            return False
        q.put_nowait(clean)
        return True

    def _dialogue_delta(self, pid: str, *, max_chars: int = 2000) -> str:
        msgs = list(getattr(self.engine, "messages", None) or ())
        if not msgs:
            return ""
        start = self._dialogue_cursor.get(pid, 0)
        if start > len(msgs):
            start = 0
        slice_msgs = msgs[start:]
        self._dialogue_cursor[pid] = len(msgs)
        parts: list[str] = []
        for m in slice_msgs[-8:]:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "")
            if role not in ("user", "assistant"):
                continue
            txt = str(m.get("content") or "")
            txt = re.sub(r"<<untrusted\b[^>]*>>.*?<<end>>", "[external content omitted]", txt, flags=re.DOTALL)
            txt = " ".join(txt.split())
            if txt:
                parts.append(f"{role}: {txt[:280]}")
        joined = "\n".join(parts)
        return joined[-max_chars:] if len(joined) > max_chars else joined

    def wants_job(self, request: AgentRequest) -> bool:
        return True

    def job_budget_s(self, cfg) -> float | None:
        return max(30.0, cfg.num("DEEP_JOB_TIMEOUT_S", 180.0))

    @property
    def timeout_s(self) -> float:
        cfg = getattr(self.engine, "cfg", None)
        return max(super().timeout_s, cfg.num("DEEP_JOB_TIMEOUT_S", 180.0) if cfg else 180.0)

    def _get_harness(self) -> NovaDeepHarness:
        if self._harness is None:
            if not available():
                raise RuntimeError("deepagents package is not installed")
            self._harness = NovaDeepHarness(self.engine, self.engine.cfg)
        return self._harness

    async def submit_approval(self, approval_id: str, decision: str) -> bool:
        orch = getattr(self.engine, "orchestrator", None)
        if orch is not None and await orch.broker.resolve_ui(approval_id, decision):
            return True
        entry = self._pending.get(approval_id)
        if entry is None:
            return False
        _, _, _, fut, adapter = entry
        if not fut.done():
            fut.set_result("approve" if decision == "approve" else "reject")
        adapter.clear_approval()
        return True

    async def execute(self, request: AgentRequest) -> tuple[dict, str]:
        job_id = str(request.context.get("job_id") or "")
        pid = resolve_active_pid(self.engine, request.context.get("pid"))
        profile_text = "\n".join(getattr(self.engine, "system_extra", []) or [])
        harness = self._get_harness()
        adapter = AgentUIAdapter(self.engine, job_id=job_id)
        adapter.start(request.request[:60])
        orch = getattr(self.engine, "orchestrator", None)
        broker = orch.broker if orch is not None else ElicitationBroker(self.engine)

        def _emit_job_progress(text: str, data: dict[str, Any] | None = None) -> None:
            try:
                loop = asyncio.get_running_loop()
            except RuntimeError:
                return
            if text and request.progress is not None:
                loop.create_task(request.progress(text))
            if data and request.update is not None:
                loop.create_task(request.update(data))

        def _on_event(ev: dict[str, Any]) -> None:
            kind = ev.get("type")
            if kind == "todos":
                todos = ev.get("todos") or []
                adapter.set_todos(todos)
                topics = [
                    {
                        "title": str(t.get("content") or t.get("title") or "")[:80],
                        "state": (
                            "done" if str(t.get("status") or "").lower() in ("completed", "done")
                            else "active" if str(t.get("status") or "").lower() in ("in_progress", "active")
                            else "waiting"
                        ),
                    }
                    for t in todos
                    if isinstance(t, dict) and (t.get("content") or t.get("title"))
                ]
                _emit_job_progress("Planning", {"topics": topics} if topics else None)
            elif kind == "subagent":
                name = str(ev.get("name", "subagent"))
                status = str(ev.get("status", "running"))
                summary = str(ev.get("summary", ""))
                adapter.update_subagent(name, status, summary)
                _emit_job_progress(f"Delegating {name}: {status}")
            elif kind == "steered":
                _emit_job_progress("Updating the plan")

        run_key = job_id or f"run-{id(request)}"
        steer_q: asyncio.Queue[str] = asyncio.Queue()
        self._steer_queues[run_key] = steer_q
        persistent_tid = str(
            request.context.get("thread_id")
            or ("" if request.context.get("new_thread") else f"nova-deep-{pid or 'driver'}")
        )
        delta = self._dialogue_delta(pid or "driver")
        prompt_text = f"Recent driver dialogue:\n{delta}\n\nTask: {request.request}" if delta else request.request

        try:
            compiled = await harness.compile(pid=pid, profile_text=profile_text)
            agent, obl, out = compiled
            res = await harness.run(
                prompt_text,
                pid=pid,
                thread_id=persistent_tid or None,
                on_event=_on_event,
                compiled=compiled,
                steer_queue=steer_q,
            )

            while res.interrupted and res.interrupts:
                intr = res.interrupts[0]
                aid = intr["id"]
                tool_name = str(intr["tool"])
                svc, _, rest = tool_name.partition("_")
                auth_req = "face" if tool_name == "shop_request_checkout" else "spoken"
                ok, _choice = await broker.elicit_one_time(
                    ElicitationRequest(
                        id=aid,
                        source="policy",
                        service=svc if rest else "",
                        tool=tool_name,
                        title=f"Confirm {tool_name.replace('_', ' ')}",
                        message=intr.get("description") or f"Allow {tool_name.replace('_', ' ')} once? Say yes or tap approve.",
                        auth_required=auth_req,
                    ),
                    speak=(auth_req != "face"),
                    adapter=adapter,
                    timeout_s=90.0,
                )
                decision = "approve" if ok else "reject"
                if ok:
                    if rest:
                        broker.issue_permit(pid, svc, rest)
                    broker.issue_permit(pid, "", tool_name)

                res = await harness.resume(
                    agent, res.thread_id, decision,
                    obligations=obl, outcomes=out, on_event=_on_event, steer_queue=steer_q,
                )

            adapter.finish("Completed")
            brief = _text_to_brief(request.request, res.text)
            return {"thread_id": res.thread_id, "todos": res.todos, "text": res.text, "brief": brief}, res.text
        except Exception:
            adapter.finish("Failed")
            raise
        finally:
            self._steer_queues.pop(run_key, None)
