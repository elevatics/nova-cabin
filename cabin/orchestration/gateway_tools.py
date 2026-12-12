"""Unified Gateway Contract for task lifecycle & HITL resolution.

Exposes:
- ``TaskOperations``: authoritative task lookup, status snapshot, steering, and confirmed cancel.
- Layer 1 Gateway tools registered via ``engine.tools.extend``:
  * ``agent_task_status``
  * ``agent_task_update``
  * ``agent_task_cancel``
  * ``respond_permission``
"""
from __future__ import annotations

from typing import Any

_JOB_TO_A2A_STATE = {
    "running": "working",
    "done": "completed",
    "failed": "failed",
    "cancelled": "canceled",
}


class TaskOperations:
    """Single authority over background AgentJobs + A2AMesh task ledger and pending permissions."""

    def __init__(self, engine, jobs) -> None:
        self.engine = engine
        self.jobs = jobs

    def _resolve_job(self, job_id: str = "", *, running_only: bool = False):
        jid = (job_id or "").strip()
        if jid and jid in self.jobs.jobs:
            job = self.jobs.jobs[jid]
            if not running_only or not job.finished:
                return job
            return None
        candidates = list(reversed(list(self.jobs.jobs.values())))
        if running_only:
            candidates = [j for j in candidates if not j.finished]
        return candidates[0] if candidates else None

    def list_tasks(self) -> list[dict[str, Any]]:
        """Unified A2A-aligned task ledger combining ``AgentJobs`` and ``A2AMesh`` tasks."""
        entries: list[dict[str, Any]] = []
        for job in self.jobs.jobs.values():
            a2a_state = "input-required" if getattr(job, "question", "") and not job.finished else _JOB_TO_A2A_STATE.get(job.status, "working")
            entries.append({
                "source": "agent_jobs",
                "task_id": job.id,
                "agent": job.agent,
                "title": job.title,
                "status": job.status,
                "a2a_state": a2a_state,
                "progress": job.progress,
                "question": job.question,
                "finished": bool(job.finished),
            })
        a2a = getattr(getattr(self.engine, "orchestrator", None), "a2a", None)
        a2a_tasks = getattr(a2a, "_tasks", None) if a2a is not None else None
        if isinstance(a2a_tasks, dict):
            for tid, ctx in a2a_tasks.items():
                st_val = getattr(getattr(ctx, "state", None), "value", str(getattr(ctx, "state", "submitted")))
                entries.append({
                    "source": "a2a_mesh",
                    "task_id": tid,
                    "context_id": getattr(ctx, "context_id", ""),
                    "agent": getattr(ctx, "agent_id", ""),
                    "title": str(getattr(ctx, "prompt", ""))[:60],
                    "status": st_val,
                    "a2a_state": st_val,
                    "progress": getattr(ctx, "summary", ""),
                    "question": "",
                    "finished": st_val in ("completed", "failed", "canceled"),
                })
        return entries

    def status(self, job_id: str = "") -> dict[str, Any]:
        job = self._resolve_job(job_id, running_only=False)
        if job is None:
            tasks = self.list_tasks()
            active = [t for t in tasks if not t["finished"]]
            return {
                "found": False,
                "status": "none",
                "running_count": len(active),
                "active_tasks": active,
            }
        running_count = sum(1 for j in self.jobs.jobs.values() if not j.finished)
        a2a_state = "input-required" if getattr(job, "question", "") and not job.finished else _JOB_TO_A2A_STATE.get(job.status, "working")
        return {
            "found": True,
            "job_id": job.id,
            "agent": job.agent,
            "title": job.title,
            "status": job.status,
            "ledger_state": a2a_state,
            "progress": job.progress,
            "question": job.question,
            "summary": job.summary[:320] if job.summary else "",
            "error": job.error,
            "running_count": running_count,
            "active_tasks": [t for t in self.list_tasks() if not t["finished"]],
        }

    def update(self, instruction: str, job_id: str = "") -> dict[str, Any]:
        job = self._resolve_job(job_id, running_only=True)
        if job is None:
            return {"status": "not_found", "job_id": job_id}
        st = self.jobs.steer_status(job.id, instruction)
        return {"status": st, "job_id": job.id, "agent": job.agent}

    async def cancel(self, job_id: str = "") -> dict[str, Any]:
        job = self._resolve_job(job_id, running_only=True)
        if job is None:
            return {"status": "not_found", "job_id": job_id}
        ok = await self.jobs.cancel(job.id)
        return {"status": "cancelling" if ok else "not_found", "job_id": job.id, "agent": job.agent}

    async def respond_permission(self, decision: str, request_id: str = "") -> dict[str, Any]:
        dec = "approve" if str(decision).strip().lower() in ("approve", "yes", "allow", "allow_once", "ok") else "reject"
        broker = getattr(getattr(self.engine, "orchestrator", None), "broker", None)
        if broker is not None and await broker.resolve_ui(request_id, dec):
            return {"resolved": True, "decision": dec, "source": "elicitation_broker"}
        gate = getattr(self.engine, "google_gate", None)
        if gate is not None:
            fut = getattr(gate, "_pending", None)
            if fut is not None and not fut.done():
                fut.set_result(dec == "approve")
                return {"resolved": True, "decision": dec, "source": "google_gate"}
        return {"resolved": False, "reason": "No confirmation request is waiting."}


def install_gateway_tools(engine, jobs) -> TaskOperations:
    ops = TaskOperations(engine, jobs)
    schemas = [
        {
            "type": "function",
            "function": {
                "name": "agent_task_status",
                "description": (
                    "Check status and progress of the active or most recent background agent task "
                    "(research, deep coordinator, or workspace job)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "job_id": {"type": "string", "description": "Optional job id; omit for the latest job"}
                    },
                    "required": [],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "agent_task_update",
                "description": (
                    "Steer or refine a running background research or deep-coordinator task "
                    "(for example, add a topic, change constraints, or exclude something)."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "instruction": {"type": "string", "description": "The driver's update in plain words"},
                        "job_id": {"type": "string", "description": "Optional job id; omit for active running job"},
                    },
                    "required": ["instruction"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "agent_task_cancel",
                "description": (
                    "Cancel a running background task when the driver explicitly asks to stop or cancel it. "
                    "Speaking over Nova never cancels background tasks."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "job_id": {"type": "string", "description": "Optional job id; omit for latest running job"}
                    },
                    "required": [],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "respond_permission",
                "description": "Submit a one-time approve or reject decision for a pending HITL confirmation.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "decision": {"type": "string", "enum": ["approve", "reject"]},
                        "request_id": {"type": "string", "description": "Optional confirmation request id"},
                    },
                    "required": ["decision"],
                },
            },
        },
    ]

    async def agent_task_status(job_id: str = ""):
        return ops.status(job_id), None, None

    async def agent_task_update(instruction: str = "", job_id: str = ""):
        res = ops.update(instruction, job_id)
        if res["status"] == "queued":
            res["instruction"] = "Acknowledge in one short sentence and continue conversation without waiting."
        return res, None, None

    async def agent_task_cancel(job_id: str = ""):
        res = await ops.cancel(job_id)
        if res["status"] == "cancelling":
            res["instruction"] = "Confirm concisely that you are cancelling the background task."
        else:
            res["instruction"] = "Tell the driver no background task is currently running."
        return res, None, None

    async def respond_permission(decision: str = "reject", request_id: str = ""):
        return await ops.respond_permission(decision, request_id), None, None

    tools = getattr(engine, "tools", None)
    if tools is not None and hasattr(tools, "extend"):
        tools.extend(
            schemas,
            {
                "agent_task_status": agent_task_status,
                "agent_task_update": agent_task_update,
                "agent_task_cancel": agent_task_cancel,
                "respond_permission": respond_permission,
            },
            {
                "agent_task_status": "Checking background task",
                "agent_task_update": "Updating background task",
                "agent_task_cancel": "Stopping background task",
                "respond_permission": "Applying confirmation",
            },
        )
    return ops


__all__ = ["TaskOperations", "install_gateway_tools"]
