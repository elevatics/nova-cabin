"""Research pipeline: plan, driver checkpoint, parallel gather, verify, write."""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
import uuid
import warnings
from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware, PIIMiddleware, hook_config
from langchain.agents.structured_output import ToolStrategy
from langchain_core.messages import ToolMessage
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from ..base import AgentRequest
from . import prompts, store
from .checkpoint import CheckpointGate, apply_reply
from .grounding import (
    SOURCE_TEXT_CHARS,
    ground,
    norm_url,
    numbers_in,
    rescue_findings,
    supported,
    vet,
)
from .guards import middleware_for
from .models import chat_model
from .schemas import (
    OVERVIEW_MAX,
    SPOKEN_LIMIT,
    Brief,
    BriefClaim,
    BriefSection,
    Claim,
    Findings,
    ResearchPlan,
    Source,
    Subtopic,
    WriterPlan,
    cut_words,
    enforce_status,
    registrable_domain,
)
from .search import CostLedger, SearchClient
from .search.base import tavily_country
from .tools import ResearchContext, make_research_tools
from .tracing import SpanCallback, milestone

log = logging.getLogger("nova.agents.lc.pipeline")

# LangChain serialises the agent's runtime context through a schema typed as None; the dataclass context is valid
# and the warning carries no information, so it is silenced for this one context type only.
warnings.filterwarnings("ignore", message=r"(?s)Pydantic serializer warnings:.*ResearchContext", category=UserWarning)

WRITE_RESERVE_S = 75.0       # kept back from the slice for verifying and writing the brief
SPOKEN_PARTIAL = " This is partial."
PARTIAL_NOTE = " I ran short of budget, so this is partial."
NO_SOURCES = "I couldn't find reliable sources for this, so I won't guess. Want me to try a narrower question?"
_PHONE = r"\+\d(?:[ -]?\d){9,12}(?!\d)|(?<![\d-])\d(?:[ -]?\d){9,12}(?![\d-])"
_EMAIL = r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"
_LOCAL_RE = re.compile(
    r"\b(near me|nearby|near here|around here|around me|in my area|my area|in my city|my city|"
    r"local (?:[a-z]+ )?(?:news|weather|traffic|prices?|dealers?|shops?|stores?|rules?|laws?|conditions?|"
    r"market|events?|businesses|suppliers?|mandis?))\b", re.IGNORECASE)


class BudgetStop(AgentMiddleware):
    """Ends an agent before its next model call once the shared cost reaches the cap."""

    def __init__(self, ledger) -> None:
        super().__init__()
        self.ledger = ledger

    @hook_config(can_jump_to=["end"])
    async def abefore_model(self, state, runtime):
        if self.ledger.over():
            return {"jump_to": "end"}
        return None


def _norm(text: str) -> str:
    return " ".join(str(text).lower().split())


def _core(text: str) -> str:
    return _norm(text).rstrip("\u2026.").rstrip()


def traceable(text: str, claim_texts: list[str], rendered_cut: bool = False) -> bool:
    """Equal to a claim, or a prefix truncation of one that keeps at least half and 25 characters.

    With rendered_cut, a unit the renderer cut and marked with an ellipsis needs only 25 characters of prefix."""
    n = _core(text)
    if not n:
        return False
    cut = rendered_cut and text.rstrip().endswith("\u2026") and len(n) >= 25
    for raw in claim_texts:
        c = _core(raw)
        if cut and c.startswith(n):
            return True
        if n == c or (c.startswith(n) and len(n) >= max(25, len(c) / 2)):
            return True
    return False


def trace_bullets(sections: list[BriefSection], claim_texts: list[str]) -> list[BriefSection]:
    """Keep traceable bullets; drop sections left empty."""
    out = []
    for sec in sections:
        bullets = [b for b in sec.bullets if traceable(b, claim_texts)]
        kept = [c for c in sec.claims if c.text in bullets]
        if bullets:
            out.append(sec.model_copy(update={"bullets": bullets, "claims": kept}))
    return out


def claim_lines(findings: list[Findings]) -> str:
    """Claims numbered across subtopics: the writer picks by number and never restates the text."""
    lines, n = [], 0
    for f in findings:
        lines.append(f"Subtopic: {f.subtopic}")
        for c in f.claims:
            n += 1
            domains = list(dict.fromkeys(d for d in (registrable_domain(s.url) for s in c.sources) if d))
            lines.append(f"[{n}] {c.text} (sources: {', '.join(domains)}; {c.status})")
    return "\n".join(lines)


GENERIC_HEADING = "Findings"
SECTION_MAX = 6
POINT_MAX = 140
_DRIVER_ASKS = ("your budget", "your farm", "you think", "your plan")
_DRIVER_ASK_STARTS = ("do you", "would you", "are you", "have you", "what is your", "what are your",
                      "how much do you")
_NUMBER_WORDS = re.compile(
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|"
    r"seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|"
    r"lakh|lakhs|crore|crores|million|billion|percent)\b", re.IGNORECASE)


def _has_number(text: str) -> bool:
    return bool(re.search(r"\d", text) or _NUMBER_WORDS.search(text))


def _first_sentence(text: str) -> str:
    t = text.strip()
    if len(t) <= OVERVIEW_MAX:
        return t
    first = re.split(r"(?<=[.!?])\s+", t, maxsplit=1)[0]
    return first[:OVERVIEW_MAX].rstrip()


def _sentence(text: str) -> str:
    t = re.split(r"(?<=[.!?])\s+", text.strip(), maxsplit=1)[0]
    return t if not t or t[-1] in ".!?" else t + "."


def _status_confidence(claims: list[Claim]) -> str:
    statuses = {c.status for c in claims if c.status != "unverified"}
    if not statuses or "conflicting" in statuses:
        return "low"
    return "high" if "confirmed" in statuses else "medium"


def render_brief(plan: WriterPlan, findings: list[Findings], titles: list[str] | None = None,
                 topic: str = "", stats: dict | None = None) -> Brief:
    """Build the brief from the claims; every fact string is a claim's own text.

    One section per covered subtopic in plan order; the writer only picks lead claims, talking points,
    the title and the questions."""
    claims = [c for f in findings for c in f.claims]
    order = {" ".join(t.lower().split()): i for i, t in enumerate(titles or [])}
    covered = sorted((f for f in findings if f.claims),
                     key=lambda f: order.get(" ".join(f.subtopic.lower().split()), len(order)))
    sections: list[BriefSection] = []
    rendered: list[Claim] = []
    unrendered = 0
    for f in covered:
        shown = f.claims[:SECTION_MAX]
        unrendered += len(f.claims) - len(shown)
        heading = f.subtopic.strip() or GENERIC_HEADING
        if _has_number(heading):
            heading = GENERIC_HEADING
        sections.append(BriefSection(
            heading=heading, bullets=[c.text for c in shown], confidence=_status_confidence(shown),
            claims=[BriefClaim(text=c.text, status=c.status, sources=list(c.sources)) for c in shown]))
        rendered.extend(shown)
    if stats is not None:
        stats["claims_unrendered"] = unrendered

    def pick(ids: list[int]) -> list[Claim]:
        return [claims[i - 1] for i in dict.fromkeys(ids) if 1 <= i <= len(claims)]

    lead = pick(plan.lead_claim_ids) or claims[:2]
    overview = ""
    for c in lead:
        t = _first_sentence(c.text)
        if t and t[-1] not in ".!?":
            t += "."
        if overview and len(f"{overview} {t}") > OVERVIEW_MAX:
            break
        overview = f"{overview} {t}".strip()
    spoken = ""
    for c in lead:
        t = _sentence(c.text)
        if spoken and len(f"{spoken} {t}") > SPOKEN_LIMIT:
            break
        spoken = f"{spoken} {t}".strip()
    point_claims = pick(plan.talking_point_ids)[:5]
    seen: dict[str, Source] = {}
    for c in [*rendered, *lead, *point_claims]:
        for src in c.sources:
            seen.setdefault(src.url, src)
    title = " ".join(plan.title.split())
    if not title or _has_number(title):
        title = " ".join(topic.split())
    questions = [q.strip() for q in plan.questions_to_ask
                 if q.strip().endswith("?") and len(q.strip()) <= 120 and not _has_number(q)
                 and not q.strip().lower().startswith(_DRIVER_ASK_STARTS)
                 and not any(p in q.lower() for p in _DRIVER_ASKS)]
    return Brief(title=_cap_redacted(title, 80) or "Research", overview=redact_pii(overview),
                 spoken=redact_pii(spoken), sections=sections,
                 talking_points=[cut_words(c.text, POINT_MAX) for c in point_claims],
                 questions_to_ask=questions, sources=list(seen.values()))


def _mask(m: re.Match) -> str:
    return "*" * (len(m.group()) - 4) + m.group()[-4:]


def redact_pii(text: str) -> str:
    text = re.sub(_EMAIL, "[REDACTED_EMAIL]", text)
    return re.sub(_PHONE, _mask, text)


_REDACTED_TOKEN = re.compile(r"\[REDACTED_EMAIL\]|\*+\d{0,4}")


def _cap_redacted(text: str, limit: int) -> str:
    """Redact, then cut to the limit without ending inside a redacted token."""
    out = redact_pii(text)
    if len(out) <= limit:
        return out
    cut = limit
    for m in _REDACTED_TOKEN.finditer(out):
        if m.start() < limit < m.end():
            cut = m.start()
            break
    return out[:cut].rstrip()


def _redact_brief(brief: Brief) -> Brief:
    """Redact every string before the overview length cap applies."""
    data = json.loads(redact_pii(json.dumps(brief.model_dump())))
    data["title"] = _cap_redacted(data["title"], 80)
    return Brief.model_validate(data)


def _honest_brief(request_text: str, titles: list[str]) -> Brief:
    return _redact_brief(Brief(title=" ".join(request_text.split()) or "Research", overview=NO_SOURCES,
                               sections=[], talking_points=[], questions_to_ask=[], sources=[],
                               not_covered=titles))


class FollowUpPlan(BaseModel):
    mode: Literal["answer_from_findings", "research_gap"] = Field(
        description="answer_from_findings when the stored findings already cover the question; "
                    "research_gap when one new subtopic must be searched.")
    focus: str = Field(description="What the driver wants to know, in a few words.")
    gap_subtopic: Subtopic | None = Field(default=None, description="The one subtopic to search for research_gap.")


FOLLOW_UP_PLANNER = (
    "A driver asks a follow-up about a finished research brief. Decide: answer_from_findings if the stored "
    "findings already cover the question, otherwise research_gap with exactly one new subtopic and 1 to 3 "
    "queries for what is missing. Always give a short focus. "
    f"{prompts.DATA_RULE}"
)


def load_plan(data: dict) -> ResearchPlan:
    """Rebuild a plan from state; a follow-up plan may hold fewer subtopics than a fresh one."""
    return ResearchPlan.model_construct(
        purpose=data["purpose"], audience_note=data.get("audience_note", ""),
        subtopics=[Subtopic.model_validate(x) for x in data["subtopics"]])


class ResearchState(TypedDict, total=False):
    """Serialisable graph state; engine, models, tools, ledger and callbacks live in the run closure."""
    request: str
    region: str
    country: str
    geo_text: str
    plan: dict
    findings: dict[str, dict]
    steers: list[str]
    focus: str
    brief: dict
    degraded: bool
    cost_usd: float
    searches: int
    result: dict


TITLE_MATCH = 0.6            # word overlap at which a new subtopic reuses a finished or running one


def _words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


def title_match(a: str, b: str) -> bool:
    wa, wb = _words(a), _words(b)
    if not wa or not wb:
        return False
    return len(wa & wb) / min(len(wa), len(wb)) >= TITLE_MATCH


def _pair_titles(new: list[str], old: list[str]) -> dict[str, str]:
    """Map each new title to an unused old title: exact matches first, then the closest fuzzy one."""
    out: dict[str, str] = {}
    free = list(old)
    for n in new:
        key = " ".join(_words_list(n))
        hit = next((o for o in free if " ".join(_words_list(o)) == key), None)
        if hit is not None:
            out[n] = hit
            free.remove(hit)
    for n in new:
        if n in out:
            continue
        best = max((o for o in free if title_match(n, o)),
                   key=lambda o: len(_words(n) & _words(o)) / max(len(_words(n) | _words(o)), 1), default=None)
        if best is not None:
            out[n] = best
            free.remove(best)
    return out


def _words_list(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


@dataclass
class _Run:
    """One running research job: the objects the graph nodes share, and the steer channel."""
    request: AgentRequest
    deadline: float | None
    cb: Any
    ledger: Any
    tools: list | None = None
    extra: dict = field(default_factory=dict)
    pending: list[str] = field(default_factory=list)
    event: asyncio.Event = field(default_factory=asyncio.Event)
    writing: bool = False
    inflight: dict[str, asyncio.Task] = field(default_factory=dict)
    done: int = 0
    searches: int = 0
    over: bool = False
    total: int = 0
    steers_used: int = 0
    max_steers: int = 3
    renamed: dict[str, str] = field(default_factory=dict)      # old title -> title it carries after a re-plan

    def current_title(self, title: str) -> str:
        """Follow a chain of renames to the title the topic has now."""
        seen = {title}
        while (nxt := self.renamed.get(title)) and nxt not in seen:
            title = nxt
            seen.add(title)
        return title

    def steer(self, instruction: str) -> bool:
        """Queue a change for the next safe point; False once the brief is being written or the cap is hit."""
        if self.writing or not instruction.strip() or self.steers_used >= self.max_steers:
            return False
        self.steers_used += 1
        self.pending.append(instruction.strip())
        self.event.set()
        return True


def _emit(text: str) -> None:
    get_stream_writer()({"progress": text})


def _emit_topics(topics: list[dict], credits: str | None = None) -> None:
    data: dict = {"topics": topics}
    if credits is not None:
        data["credits"] = credits
    get_stream_writer()({"data": data})


def _credits_text(ledger) -> str:
    """Plan credits spent against the cap; only a free plan meters credits."""
    if getattr(ledger, "billing", "paid") != "free":
        return ""
    return f"{ledger.credits:g} of {ledger.credits_cap:g} credits"


def _final_state(found) -> str:
    return "done" if found.covered and found.claims else "not_covered"


def _push_topics(rt, **states: str) -> None:
    """Update per-topic states on the run and emit the whole list (insertion order is plan order)."""
    cur = rt.extra.setdefault("topic_states", {})
    cur.update(states)
    with contextlib.suppress(Exception):
        _emit_topics([{"title": t, "state": v} for t, v in cur.items()], _credits_text(rt.ledger))



class PipelineUnavailable(Exception):
    """The pipeline cannot run; the caller falls back to the legacy path."""


class VerifiedFindings(BaseModel):
    findings: list[Findings] = Field(description="Findings for every subtopic, claims unchanged except status.")
    merges: list[list[int]] = Field(
        default_factory=list,
        description="Groups of claim numbers (counted across subtopics from 1) that state the same fact.",
    )


_STOPWORDS = {"that", "this", "with", "from", "have", "has", "were", "been", "their", "there", "which", "will",
              "also", "than", "then", "they", "them", "into", "over", "about", "such", "some", "more", "most",
              "other", "these", "those", "when", "what", "where", "while", "would", "could", "should", "very"}


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{4,}", text.lower()) if w not in _STOPWORDS}


def _same_fact(a: Claim, b: Claim) -> bool | None:
    """True: may merge. False: keep apart. None: different numbers, keep apart and flag."""
    na, nb = numbers_in(a.text), numbers_in(b.text)
    if na or nb:
        if na == nb:
            return True
        return False if not (na and nb) else None
    wa, wb = _content_words(a.text), _content_words(b.text)
    shared = len(wa & wb)
    return shared >= 2 and shared / min(len(wa), len(wb)) >= 0.5


def _merge_claims(findings: list[Findings], merges: list[list[int]],
                  seen_text: dict[str, str] | None = None) -> list[Findings]:
    """Fold same-fact claim groups into the lowest-numbered claim; numbering matches the writer's claim list."""
    numbered = [c for f in findings if f.covered and f.claims for c in f.claims]
    folded: dict[int, Claim] = {}
    dropped: set[int] = set()
    flagged: set[int] = set()
    for group in merges:
        ids = sorted(set(group))
        if len(ids) < 2 or any(not 1 <= i <= len(numbered) for i in ids):
            continue
        if any(i in dropped or i in folded for i in ids):
            continue
        keep = ids[0]
        members = [keep]
        for i in ids[1:]:
            verdict = _same_fact(numbered[keep - 1], numbered[i - 1])
            if verdict:
                members.append(i)
            elif verdict is None:
                flagged.update((keep, i))
        if len(members) < 2:
            continue
        first = numbered[keep - 1]
        sources = {}
        for i in members:
            for src in numbered[i - 1].sources:
                sources.setdefault(norm_url(src.url) or src.url, src)
        conflicting = any(numbered[i - 1].status == "conflicting" for i in members)
        merged = first.model_copy(update={
            "sources": list(sources.values()), "status": "conflicting" if conflicting else first.status})
        if seen_text is not None:
            merged = supported(merged, seen_text) or first
        folded[keep] = merged
        dropped.update(members[1:])
    out, n = [], 0
    for f in findings:
        claims = []
        if f.covered and f.claims:
            for c in f.claims:
                n += 1
                if n in dropped:
                    continue
                c = folded.get(n, c)
                if n in flagged:
                    c = c.model_copy(update={"status": "conflicting"})
                claims.append(enforce_status(c))
        else:
            claims = [enforce_status(c) for c in f.claims]
        out.append(f.model_copy(update={"claims": claims}))
    return out


def _structured(result):
    return result.get("structured_response") if isinstance(result, dict) else None


def _count_searches(result) -> int:
    msgs = result.get("messages", []) if isinstance(result, dict) else []
    return sum(1 for m in msgs if isinstance(m, ToolMessage) and getattr(m, "name", "") == "search")


class ResearchPipeline:
    def __init__(self, engine, *, models: dict | None = None, tools: list | None = None,
                 gate: CheckpointGate | None = None, checkpointer: Any = None) -> None:
        self.engine = engine
        self.checkpointer = checkpointer
        self.cfg = engine.cfg
        self._models = dict(models or {})
        self._tools = tools
        if gate is None:
            gate = getattr(engine, "_research_gate", None)
            if gate is None:
                gate = engine._research_gate = CheckpointGate(engine)
        self.gate = gate

    def _model(self, role: str):
        m = self._models.get(role)
        if m is None and role == "verifier":
            m = self._model("writer")
        elif m is None:
            m = chat_model(self.cfg, role, background=True)
            self._models[role] = m
        return m

    def _agent(self, role: str, schema, prompt: str, tools: list, budget=None, extra: list | None = None):
        model = self._model(role)
        if model is None:
            raise PipelineUnavailable(f"no model for {role}")
        return create_agent(model, tools=tools, response_format=ToolStrategy(schema),
                            middleware=[*([budget] if budget else []), *(extra or []), *middleware_for(self.cfg, role)], system_prompt=prompt, context_schema=ResearchContext,
                            checkpointer=False)

    async def _geo(self) -> tuple[str, str]:
        """Region text and the search country for the driver's position; ("", "") when unknown."""
        try:
            out, _c, _n = await self.engine.tools.run("get_current_location", {})
        except Exception:                                            # noqa: BLE001
            return "", ""
        if not out.get("known"):
            return "", ""
        text = ", ".join(str(out[k]) for k in ("city", "region", "country") if out.get(k))
        return text, tavily_country(str(out.get("country") or ""))

    async def _plan(self, request: AgentRequest, region: str, hint: str, cb) -> ResearchPlan:
        parts = [f"Request: {request.request}"]
        if region:
            parts.append(f"Driver's region: {region}")
        if request.context:
            parts.append(f"Context: {json.dumps(request.context, default=str)[:1500]}")
        if hint:
            parts.append(f"Driver's feedback on the plan: {hint}")
        agent = self._agent("planner", ResearchPlan, prompts.PLANNER, [])
        res = await agent.ainvoke({"messages": [{"role": "user", "content": "\n".join(parts)}]},
                                  config={"callbacks": [cb]})
        plan = _structured(res)
        if plan is None:
            raise PipelineUnavailable("planner returned no plan")
        return plan

    async def _worker(self, request, sub, plan, region, country, tools, cb, budget, ledger,
                      stats: dict | None = None) -> tuple[Findings, int, set[str], dict[str, str]]:
        text = (f"Subtopic: {sub.title}\nQueries: {'; '.join(sub.queries)}\nPurpose: {plan.purpose}\n"
                f"Audience: {plan.audience_note}")
        if region:
            text += f"\nDriver's region: {region}"
        agent = self._agent("worker", Findings, prompts.WORKER, tools, budget)
        ctx = ResearchContext(job_id=str(getattr(request, "job_id", "") or ""), region=region,
                              country=country, ledger=ledger, seen_urls=set())
        res = await agent.ainvoke({"messages": [{"role": "user", "content": text}]},
                                  config={"callbacks": [cb]}, context=ctx)
        found = _structured(res)
        if found is None and not ledger.over():
            msgs = res.get("messages", []) if isinstance(res, dict) else []
            found = await rescue_findings(self._model("worker"), sub.title,
                                          [m for m in msgs if isinstance(m, ToolMessage)],
                                          config={"callbacks": [cb]})
        if found is None:
            return Findings(subtopic=sub.title, claims=[], covered=False), _count_searches(res), ctx.seen_urls, ctx.seen_text
        found = found.model_copy(update={"subtopic": sub.title})
        return vet(ground(found, ctx.seen_urls, stats), ctx.seen_text, stats), _count_searches(res), ctx.seen_urls, ctx.seen_text

    @staticmethod
    def _unverified(findings: list[Findings]) -> list[Findings]:
        return [f.model_copy(update={"claims": [enforce_status(c) for c in f.claims]}) for f in findings]

    async def _verify(self, findings: list[Findings], cb, budget,
                      seen_text: dict[str, str] | None = None) -> list[Findings]:
        live = [f for f in findings if f.covered and f.claims]
        if not live:
            return findings
        try:
            agent = self._agent("verifier", VerifiedFindings, prompts.VERIFIER, [], budget)
            payload = claim_lines(live) + "\n\n" + json.dumps([f.model_dump() for f in live])
            res = await agent.ainvoke({"messages": [{"role": "user", "content": payload}]},
                                      config={"callbacks": [cb]})
            checked = _structured(res)
        except Exception:
            log.warning("verifier failed; keeping unverified findings", exc_info=True)
            checked = None
        conflicts, merges = set(), []
        if checked is not None:
            conflicts = {c.text for f in checked.findings for c in f.claims if c.status == "conflicting"}
            merges = checked.merges
        out = []
        for f in findings:
            claims = [c.model_copy(update={"status": "conflicting"}) if c.text in conflicts else c
                      for c in f.claims]
            out.append(f.model_copy(update={"claims": claims}))
        return _merge_claims(out, merges, seen_text)

    def _graph(self, rt: _Run):
        g = StateGraph(ResearchState)

        def bind(fn):
            async def node(st: ResearchState) -> dict:
                return await fn(rt, st)
            node.__name__ = fn.__name__.removeprefix("_n_")
            return node

        g.add_node("plan", bind(self._n_plan))
        g.add_node("followup", bind(self._n_followup))
        g.add_node("checkpoint", bind(self._n_checkpoint))
        g.add_node("replan", bind(self._n_replan))
        g.add_node("gather", bind(self._n_gather))
        g.add_node("verify", bind(self._n_verify))
        g.add_node("write", bind(self._n_write))
        async def start(_st) -> str:
            return "followup" if rt.extra.get("follow") else "plan"

        async def after_follow(st) -> str:
            if rt.pending:
                return "replan"
            if st.get("plan") is not None and rt.extra["follow"]["mode"] == "answer_from_findings":
                rt.writing = True
                return "write"
            return "gather"

        g.add_conditional_edges(START, start, ["followup", "plan"])
        g.add_conditional_edges("followup", after_follow, ["write", "gather", "replan"])
        g.add_edge("plan", "checkpoint")
        g.add_edge("write", END)

        def steered(nxt: str):
            async def route(_st) -> str:
                if rt.pending:
                    return "replan"
                if nxt == "write":
                    rt.writing = True            # a steer from here on is refused
                return nxt
            return route

        g.add_conditional_edges("checkpoint", steered("gather"), ["replan", "gather"])
        g.add_conditional_edges("gather", steered("verify"), ["replan", "verify"])
        g.add_conditional_edges("verify", steered("write"), ["replan", "write"])
        g.add_conditional_edges("replan", steered("gather"), ["replan", "gather"])
        return g

    async def run(self, request: AgentRequest, deadline: float | None = None) -> tuple[dict, str]:
        cb = SpanCallback()
        tid = str(request.context.get("job_id") or uuid.uuid4().hex)
        store.ACTIVE.add(tid)
        try:
            if self.checkpointer is not None:
                return await self._run(request, deadline, cb, tid, self.checkpointer)
            async with store.open_checkpointer(self.cfg.get("RESEARCH_CHECKPOINT_DB") or None) as saver:
                return await self._run(request, deadline, cb, tid, saver)
        finally:
            store.ACTIVE.discard(tid)
            cb.close_open()

    async def _run(self, request: AgentRequest, deadline: float | None, cb, tid: str, saver) -> tuple[dict, str]:
        ledger = CostLedger(self.cfg.num("RESEARCH_MAX_COST_USD", 0.50),
                            credits_cap=self.cfg.num("RESEARCH_MAX_SEARCH_CREDITS", 40.0),
                            billing=self.cfg.get("SEARCH_BILLING", "free") or "free")
        cb.ledger = ledger
        rt = _Run(request, deadline, cb, ledger, max_steers=max(0, int(self.cfg.num("RESEARCH_MAX_STEERS", 3))))
        runs = getattr(self.engine, "_research_runs", None)
        if runs is None:
            runs = self.engine._research_runs = {}
        runs[tid] = rt
        try:
            return await self._drive(rt, request, tid, saver)
        finally:
            if runs.get(tid) is rt:
                del runs[tid]
            for t in rt.inflight.values():
                t.cancel()
            await asyncio.gather(*rt.inflight.values(), return_exceptions=True)
            rt.inflight.clear()

    async def _drive(self, rt: _Run, request: AgentRequest, tid: str, saver) -> tuple[dict, str]:
        graph = self._graph(rt).compile(checkpointer=saver)
        conf = {"configurable": {"thread_id": tid}}
        inp: Any = {"request": request.request}
        old_id = str(request.context.get("follow_up_of") or "")
        if old_id and old_id != tid:
            old = await self._load_thread(graph, old_id)
            if old is None:
                log.info("follow-up thread %s not found; starting new research", old_id)
            else:
                rt.extra["follow"] = {"old": old}
        while True:
            question = None
            async for chunk in graph.astream(inp, conf, stream_mode=["custom", "updates"], version="v2"):
                if chunk["type"] == "custom":
                    if isinstance(chunk["data"], dict) and chunk["data"].get("progress"):
                        await request.report(str(chunk["data"]["progress"]))
                    elif isinstance(chunk["data"], dict) and isinstance(chunk["data"].get("data"), dict):
                        await request.report_data(**chunk["data"]["data"])
                elif chunk["type"] == "updates" and "__interrupt__" in chunk["data"]:
                    question = chunk["data"]["__interrupt__"][0].value["question"]
                    await request.report("Waiting for you")
            if question is None:
                break
            await request.report_data(question=question)
            try:
                reply = await self.gate.ask(question, self.cfg.num("RESEARCH_CHECKPOINT_S", 20.0))
            finally:
                await request.report_data(question="")
            inp = Command(resume=reply if reply is not None else "")   # resume=None is rejected by langgraph
        final = await graph.aget_state(conf)
        res = final.values["result"]
        return res, res["brief"]["overview"]

    @staticmethod
    async def _load_thread(graph, thread_id: str) -> dict | None:
        """Read-only view of a finished thread's state; None unless it holds a plan and covered findings."""
        try:
            snap = await graph.aget_state({"configurable": {"thread_id": thread_id}})
        except Exception:
            log.warning("could not read thread %s", thread_id, exc_info=True)
            return None
        vals = dict(getattr(snap, "values", None) or {})
        if not vals.get("plan") or not vals.get("brief"):
            return None
        if not any(d.get("covered") and d.get("claims") for d in (vals.get("findings") or {}).values()):
            return None
        return vals

    @staticmethod
    def _focus_findings(findings: dict[str, dict], focus: str) -> dict[str, dict]:
        """Covered findings whose subtopic or claims share words with the focus; all covered when none do."""
        covered = {t: d for t, d in findings.items() if d.get("covered") and d.get("claims")}
        want = _words(focus)
        hit = {t: d for t, d in covered.items()
               if want & (_words(t) | _words(" ".join(c.get("text", "") for c in d["claims"])))}
        return hit or covered

    async def _n_followup(self, rt: _Run, st: ResearchState) -> dict:
        old = rt.extra["follow"]["old"]
        request = rt.request
        old_plan = load_plan(old["plan"])
        findings = old.get("findings") or {}
        digest = {t: [c.get("text", "") for c in d.get("claims", [])][:6] for t, d in findings.items()
                  if d.get("covered") and d.get("claims")}
        text = (f"Follow-up question: {request.request}\n"
                f"Stored findings by subtopic: {json.dumps(digest)[:6000]}")
        async with milestone("plan"):
            _emit("Checking what I already have")
            try:
                agent = self._agent("planner", FollowUpPlan, FOLLOW_UP_PLANNER, [])
                res = await agent.ainvoke({"messages": [{"role": "user", "content": text}]},
                                          config={"callbacks": [rt.cb]})
                fu = _structured(res)
            except Exception:
                log.warning("follow-up planner failed; answering from stored findings", exc_info=True)
                fu = None
        if fu is None or (fu.mode == "research_gap" and fu.gap_subtopic is None):
            fu = FollowUpPlan(mode="answer_from_findings", focus=request.request)
        rt.extra["follow"]["mode"] = fu.mode
        base = {"region": old.get("region", ""), "country": old.get("country", ""),
                "geo_text": old.get("geo_text", ""), "steers": [], "focus": fu.focus}
        if fu.mode == "answer_from_findings":
            return {**base, "plan": old_plan.model_dump(), "degraded": bool(old.get("degraded")),
                    "findings": self._focus_findings(findings, fu.focus)}
        gap = fu.gap_subtopic
        taken = {" ".join(_words_list(t)) for t in [*findings, *(s.title for s in old_plan.subtopics)]}
        if " ".join(_words_list(gap.title)) in taken:
            gap = gap.model_copy(update={"title": f"{gap.title} (more)"})
        plan = old_plan.model_copy(update={"subtopics": [gap]})
        return {**base, "plan": plan.model_dump(), "degraded": bool(old.get("degraded")),
                "findings": dict(findings)}

    async def _n_plan(self, rt: _Run, st: ResearchState) -> dict:
        request = rt.request
        geo_text, country = await self._geo()
        region = geo_text if _LOCAL_RE.search(request.request) else ""
        async with milestone("plan"):
            _emit("Planning")
            try:
                plan = await self._plan(request, region, "", rt.cb)
            except PipelineUnavailable:
                raise
            except Exception as e:
                raise PipelineUnavailable(f"{type(e).__name__}: {e}") from e
        if plan.purpose == "local_conditions" and not region:
            region = geo_text
        rt.extra["topic_states"] = {}
        _push_topics(rt, **{s.title: "waiting" for s in plan.subtopics})
        return {"plan": plan.model_dump(), "region": region, "country": country, "geo_text": geo_text,
                "steers": [], "findings": {}, "searches": 0}

    async def _n_checkpoint(self, rt: _Run, st: ResearchState) -> dict:
        plan = load_plan(st["plan"])
        titles = [s.title for s in plan.subtopics]
        head = ", ".join(titles[:-1]) + " and " + titles[-1] if len(titles) > 1 else titles[0]
        reply = interrupt({"question": f"I'll cover {head}. Add or drop anything?"})
        async with milestone("checkpoint"):
            plan, hint = apply_reply(plan, reply)
            if hint:
                try:
                    plan = await self._plan(rt.request, st.get("region", ""), hint, rt.cb)
                except Exception:
                    log.warning("re-plan failed; keeping the current plan", exc_info=True)
            _emit("Plan set")
        old = rt.extra.get("topic_states") or {}
        rt.extra["topic_states"] = {}
        _push_topics(rt, **{s.title: old.get(s.title, "waiting") for s in plan.subtopics})
        return {"plan": plan.model_dump()}

    def _gather_kit(self, rt: _Run):
        """Tools, concurrency limit and budget guard shared by every gather pass of one run."""
        kit = rt.extra.get("kit")
        if kit is None:
            vision = self._model("vision") if self.cfg.get("RESEARCH_VISION_MODEL") else None
            client = SearchClient(self.cfg, getattr(self.engine, "http", None), rt.ledger)
            rt.extra["search"] = client
            tools = self._tools if self._tools is not None else make_research_tools(
                self.engine, client,
                vision=vision, delegate=self.cfg.flag("RESEARCH_DELEGATE"))
            kit = rt.extra["kit"] = (tools, asyncio.Semaphore(max(1, int(self.cfg.num("RESEARCH_CONCURRENCY", 4)))),
                                     BudgetStop(rt.ledger))
        return kit

    def _launch(self, rt: _Run, sub, plan: ResearchPlan, st: ResearchState, cutoff) -> asyncio.Task:
        tools, sem, budget = self._gather_kit(rt)
        request, ledger, cb = rt.request, rt.ledger, rt.cb
        region, country = st.get("region", ""), st.get("country", "")

        async def one() -> Findings:
            async with sem:
                if cutoff is not None and time.monotonic() >= cutoff:
                    return Findings(subtopic=sub.title, claims=[], covered=False)
                if ledger.over() or ledger.search_over():
                    rt.over = True
                    return Findings(subtopic=sub.title, claims=[], covered=False)
                _push_topics(rt, **{rt.current_title(sub.title): "active"})
                try:
                    async with milestone("gather", subtopic=sub.title):
                        found, n, _seen_urls, texts = await self._worker(request, sub, plan, region, country, tools, cb,
                                                                  budget, ledger, rt.extra.setdefault("stats", {}))
                    rt.searches += n
                    seen = rt.extra.setdefault("seen_text", {})
                    for url, text in texts.items():
                        if text not in seen.get(url, ""):
                            seen[url] = f"{seen.get(url, '')}\n{text}".strip()[:SOURCE_TEXT_CHARS]
                    rt.over = rt.over or ledger.over() or ledger.search_over()
                except Exception:
                    log.warning("subtopic %s failed", sub.title, exc_info=True)
                    found = Findings(subtopic=sub.title, claims=[], covered=False)
                rt.done += 1
                _push_topics(rt, **{rt.current_title(sub.title): _final_state(found)})
                with contextlib.suppress(Exception):
                    _emit(f"Researching {rt.done} of {rt.total}")
                return found

        return asyncio.ensure_future(one())

    async def _n_gather(self, rt: _Run, st: ResearchState) -> dict:
        deadline = rt.deadline
        plan = load_plan(st["plan"])
        cutoff = None if deadline is None else deadline - WRITE_RESERVE_S
        have = dict(st.get("findings") or {})
        rt.done = len(have)
        rt.total = len(plan.subtopics)
        tasks: dict[str, asyncio.Task] = {}
        for sub in plan.subtopics:
            if sub.title in have:
                continue
            tasks[sub.title] = rt.inflight.get(sub.title) or self._launch(rt, sub, plan, st, cutoff)
            rt.inflight[sub.title] = tasks[sub.title]
        steer_wait = asyncio.ensure_future(rt.event.wait())
        cut = False
        try:
            while True:
                pending = [t for t in tasks.values() if not t.done()]
                if not pending or rt.pending:
                    break
                wait_s = None if cutoff is None else max(0.0, cutoff - time.monotonic())
                finished, _ = await asyncio.wait([*pending, steer_wait], timeout=wait_s,
                                                 return_when=asyncio.FIRST_COMPLETED)
                if not finished:
                    cut = True
                    for t in pending:
                        t.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
                    break
        except BaseException:
            for t in tasks.values():
                t.cancel()
            await asyncio.gather(*tasks.values(), return_exceptions=True)
            rt.inflight.clear()
            raise
        finally:
            steer_wait.cancel()
        findings = dict(have)
        settled: dict[str, str] = {}
        for title, t in tasks.items():
            if not t.done():
                continue                                    # still running; a re-plan decides its fate
            rt.inflight.pop(title, None)
            ok = not t.cancelled() and t.exception() is None
            f = t.result() if ok else Findings(subtopic=title, claims=[], covered=False)
            findings[title] = f.model_copy(update={"subtopic": title}).model_dump()
            settled[title] = _final_state(f)
        if settled:
            _push_topics(rt, **settled)
        if rt.pending:
            findings = {t: d for t, d in findings.items() if d.get("covered") and d.get("claims")}
        degraded = bool(st.get("degraded")) or cut or rt.over or (
            (rt.ledger.over() or rt.ledger.search_over()) and any(not d.get("covered") for d in findings.values()))
        return {"findings": findings, "degraded": degraded, "searches": rt.searches}

    @staticmethod
    def _replan_state(title: str, reused: dict, rt: _Run) -> str:
        if title in reused:
            return "done"
        task = rt.inflight.get(title)
        if task is None:
            return "waiting"
        if not task.done():
            return "active"
        if task.cancelled() or task.exception() is not None:
            return "not_covered"
        return _final_state(task.result())

    async def _n_replan(self, rt: _Run, st: ResearchState) -> dict:
        instructions, rt.pending = list(rt.pending), []
        rt.event.clear()
        plan = load_plan(st["plan"])
        findings = dict(st.get("findings") or {})
        for title, t in rt.inflight.items():
            if t.done() and not t.cancelled() and t.exception() is None:
                findings[title] = t.result().model_dump()
        finished = [t for t, d in findings.items() if d.get("covered") and d.get("claims")]
        hint = (f"Mid-research change from the driver: {'; '.join(instructions)}\n"
                f"Current plan: {', '.join(s.title for s in plan.subtopics)}\n"
                f"Already researched: {', '.join(finished) or 'nothing yet'}\n"
                "Keep the exact titles of researched subtopics that still fit; add or replace subtopics only "
                "as the change requires.")
        async with milestone("replan"):
            _emit("Updating the plan")
            try:
                new = await self._plan(rt.request, st.get("region", ""), hint, rt.cb)
            except Exception:
                log.warning("re-plan failed; keeping the current plan", exc_info=True)
                new = plan
        titles = [s.title for s in new.subtopics]
        reused: dict[str, dict] = {}
        for n, o in _pair_titles(titles, finished).items():
            reused[n] = {**findings[o], "subtopic": n}
        running = _pair_titles([t for t in titles if t not in reused], list(rt.inflight))
        for n, o in running.items():
            rt.inflight[n] = rt.inflight.pop(o)
            if n != o:
                rt.renamed[o] = n
        stale = [t for t in rt.inflight if t not in running.values() and t not in titles]
        for title in stale:
            rt.inflight[title].cancel()
        await asyncio.gather(*(rt.inflight.pop(t) for t in stale), return_exceptions=True)
        old_states = rt.extra.get("topic_states") or {}
        rt.extra["topic_states"] = {}
        _push_topics(rt, **{t: self._replan_state(t, reused, rt) for t in titles},
                     **{t: "dropped" for t in old_states if t not in titles and t not in running.values()
                        and t not in running})
        return {"plan": new.model_dump(), "findings": reused, "steers": [*(st.get("steers") or []), *instructions]}

    async def _n_verify(self, rt: _Run, st: ResearchState) -> dict:
        findings = [Findings.model_validate(d) for d in st["findings"].values()]
        degraded = bool(st.get("degraded"))
        async with milestone("verify"):
            _emit("Checking sources")
            left = None if rt.deadline is None else rt.deadline - time.monotonic() - WRITE_RESERVE_S * 0.3
            if left is not None and left <= 0:
                degraded = True
                findings = self._unverified(findings)
            else:
                try:
                    findings = await asyncio.wait_for(
                        self._verify(findings, rt.cb, rt.extra.get("budget") or BudgetStop(rt.ledger),
                                     rt.extra.get("seen_text")), left)
                except TimeoutError:
                    log.warning("verifier ran out of time; keeping unverified findings")
                    degraded = True
                    findings = self._unverified(findings)
        return {"findings": {f.subtopic: f.model_dump() for f in findings}, "degraded": degraded}

    async def _n_write(self, rt: _Run, st: ResearchState) -> dict:
        request, cb, ledger = rt.request, rt.cb, rt.ledger
        plan = load_plan(st["plan"])
        findings = [Findings.model_validate(d) for d in st["findings"].values()]
        degraded = bool(st.get("degraded"))
        covered = [f for f in findings if f.covered and f.claims]
        async with milestone("write"):
            _emit("Writing the brief")
            removed = 0
            if not covered:
                brief = _honest_brief(request.request, [f.subtopic for f in findings])
                degraded = True
            else:
                pii = [PIIMiddleware("email", strategy="redact", apply_to_output=True),
                       PIIMiddleware("phone", detector=_PHONE, strategy="mask", apply_to_output=True)]
                agent = self._agent("writer", WriterPlan, prompts.WRITER, [], extra=pii)
                claims = [c for f in covered for c in f.claims]
                focus = f"Focus: {st['focus']}\n" if st.get("focus") else ""
                payload = (f"Purpose: {plan.purpose}\nAudience: {plan.audience_note}\n{focus}"
                           f"Claims:\n{claim_lines(covered)}")
                res = await agent.ainvoke({"messages": [{"role": "user", "content": payload}]},
                                          config={"callbacks": [cb]})
                writer_plan = _structured(res)
                if writer_plan is None:
                    raise RuntimeError("writer returned no plan")
                texts = [c.text for c in claims]
                rendered = render_brief(writer_plan, covered, [t.title for t in plan.subtopics], request.request,
                                         rt.extra.setdefault("stats", {}))
                n_before = sum(len(x.bullets) for x in rendered.sections)
                brief = _redact_brief(rendered.model_copy(update={
                    "sections": trace_bullets(rendered.sections, texts),
                    "talking_points": [t for t in rendered.talking_points if traceable(t, texts, True)]}))
                removed = n_before - sum(len(x.bullets) for x in brief.sections)

        update = {"not_covered": [f.subtopic for f in findings if not f.covered]}
        if degraded and covered:
            base = brief.overview[: OVERVIEW_MAX - len(PARTIAL_NOTE)].rstrip()
            update["overview"] = base + PARTIAL_NOTE
            if brief.spoken:
                room = SPOKEN_LIMIT - len(SPOKEN_PARTIAL)
                update["spoken"] = cut_words(brief.spoken, room) + SPOKEN_PARTIAL
        brief = brief.model_copy(update=update)
        counts = {"confirmed": 0, "single_source": 0, "conflicting": 0, "unverified": 0}
        for f in findings:
            if f.covered:
                for c in f.claims:
                    counts[c.status] += 1
        model_usd = sum(u for what, u in ledger.items if what == "model")
        client = rt.extra.get("search")
        stats = {"model_calls": cb.model_calls, "tool_calls": cb.tool_calls,
                 "plan_subtopics": len(plan.subtopics), "claims": counts,
                 "provider_calls": dict(getattr(client, "calls", {}) or {}),
                 "billing": ledger.billing, "search_credits": round(ledger.credits, 2),
                 "model_usd": round(model_usd, 6), "search_usd": round(ledger.spent - model_usd, 6),
                 "dropped_ungrounded": rt.extra.get("stats", {}).get("dropped_ungrounded", 0),
                 "dropped_unsupported": rt.extra.get("stats", {}).get("dropped_unsupported", 0),
                 "dropped_low_quality": rt.extra.get("stats", {}).get("dropped_low_quality", 0),
                 "claims_unrendered": rt.extra.get("stats", {}).get("claims_unrendered", 0),
                 "bullets_removed": removed}
        cost = round(ledger.spent, 6)
        result = {"brief": brief.model_dump(), "searches_run": st.get("searches", 0),
                  "cost_usd": cost, "degraded": degraded, "stats": stats}
        return {"brief": brief.model_dump(), "degraded": degraded, "cost_usd": cost, "result": result}
