"""Research specialist: Exa through an MCP server, the built-in web search as the fallback."""
from __future__ import annotations

import asyncio
import importlib
import json
import logging
import re
import time

from ..services.mcp_client import McpClient, McpError, result_text
from .base import Agent, AgentRequest, AgentResult

log = logging.getLogger("agents.research")
_URL_RE = re.compile(r"https?://[^\s)\]>\"']+")
_TOPIC_PREFIX_RE = re.compile(r"^(?:brief me on|deep research(?: on)?|research(?: on)?)\s*:\s*", re.IGNORECASE)
_SECTION_DEFAULTS = ("Key Findings", "Technical Details", "Market & Context")


def _clean_topic(query: str) -> str:
    stripped = _TOPIC_PREFIX_RE.sub("", " ".join(str(query or "").split())).strip()
    return stripped[:80] or "Research Brief"


def _clean_snippet(text: str, title: str = "") -> str:
    cleaned = re.sub(r"#+\s*", "", " ".join(str(text or "").split())).strip()
    if title:
        prefix = " ".join(title.split()).strip()
        if prefix and cleaned.lower().startswith(prefix.lower()):
            cleaned = cleaned[len(prefix):].lstrip(" -–—:|,")
    return cleaned[:240].strip()


def build_brief_from_hits(query: str, summary: str, hits: list[dict]) -> dict:
    """Build a deduplicated structured research brief from search hits."""
    title = _clean_topic(query)
    overview = " ".join(str(summary or "").split())
    seen_urls: dict[str, dict[str, str]] = {}
    seen_results: set[str] = set()
    seen_claims: set[str] = set()
    sections: list[dict] = []

    for idx, hit in enumerate(hits or []):
        if not isinstance(hit, dict):
            continue
        raw_label = str(hit.get("section_label") or "").strip()
        if raw_label:
            heading = raw_label[:80]
        elif idx < len(_SECTION_DEFAULTS) and len(hits) > 1:
            heading = _SECTION_DEFAULTS[idx]
        else:
            heading = _clean_topic(str(hit.get("query") or "Key Findings"))
        bullets: list[str] = []
        claims: list[dict] = []
        for res in (hit.get("results") or [])[:5]:
            if not isinstance(res, dict):
                continue
            url = str(res.get("url") or "").strip()
            src_title = " ".join(str(res.get("title") or res.get("source") or "").split())
            res_key = (url.rstrip("/").lower() if url else "") or src_title.lower()
            if res_key and res_key in seen_results:
                if url:
                    seen_urls.setdefault(url, {"title": src_title or url, "url": url})
                continue
            if res_key:
                seen_results.add(res_key)
            if url:
                seen_urls.setdefault(url, {"title": src_title or url, "url": url})
            snippet = _clean_snippet(str(res.get("snippet") or res.get("title") or ""), src_title)
            if not snippet:
                continue
            claim_key = " ".join(snippet.lower().split())[:100]
            if claim_key in seen_claims:
                continue
            seen_claims.add(claim_key)
            bullets.append(snippet)
            claims.append({
                "text": snippet,
                "status": "single_source",
                "sources": [{"title": src_title, "url": url}] if url else [],
            })
        raw_text = str(hit.get("text") or "")
        for u in _URL_RE.findall(raw_text):
            cleaned_u = u.rstrip(".,;:")
            if cleaned_u:
                seen_urls.setdefault(cleaned_u, {"title": cleaned_u, "url": cleaned_u})
        if not bullets:
            fallback_txt = _clean_snippet(str(hit.get("answer") or raw_text))
            claim_key = " ".join(fallback_txt.lower().split())[:100]
            if fallback_txt and claim_key not in seen_claims:
                seen_claims.add(claim_key)
                bullets.append(fallback_txt)
                first_url = next(iter(seen_urls.values()), None)
                claims.append({
                    "text": fallback_txt,
                    "status": "single_source",
                    "sources": [first_url] if first_url else [],
                })
        if bullets:
            sections.append({"heading": heading, "bullets": bullets, "claims": claims, "confidence": "medium"})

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

MIN_PIPELINE_SLICE_S = 60.0
MAX_DEEP_SEARCHES = 3
CALL_TIMEOUT_S = 8.0          # one Exa MCP call
DEEP_TIMEOUT_S = 9.0          # the whole multi-search answer
JOB_CALL_TIMEOUT_S = 30.0     # one Exa MCP call inside a background job
JOB_DEEP_SHARE = 0.7          # share of a job's budget for the multi-search answer; the rest is the fallback
QUICK_BUDGET_S = 6.0          # the one plain web search after deep research gives up
PIPELINE_RESERVE_MARGIN_S = 5.0   # kept back from a job's budget on top of the legacy fallback's own time
QUICK_NOTE = "I only had time for a quick web search, not deep research."
EXA_TOOL = "web_search_exa"
_DEEP_HINTS = ("research", "deep", "compare", "in depth", "in-depth", "everything about")
_NEWS_WORDS = ("news", "latest", "headlines", "today", "breaking")
_LOCAL_WORDS = ("near me", "my area", "around me", "nearby", "local", "in my city", "here")


class ResearchAgent(Agent):
    description = ("Research specialist: current facts, news, prices and comparisons from the web. "
                   "Set context.deep=true for a multi-search answer with a short synthesis; a deep request runs in the "
                   "background and returns status 'started', so tell the driver you are looking into it and "
                   "do not answer yet. When the driver asks about a brief you recently produced (see the 'Last brief' line), "
                   "pass context.follow_up_of=<that job id>: the answer comes from the saved research first and "
                   "only the gap is searched.")

    def __init__(self, engine) -> None:
        super().__init__("research", engine)
        self.mcp: McpClient | None = None

    def wants_job(self, request: AgentRequest) -> bool:
        """Only a deep, multi-search request is worth a background job; a plain lookup stays inside the turn."""
        return self._is_deep(request)

    @staticmethod
    def _is_deep(request: AgentRequest) -> bool:
        return bool(request.context.get("deep") or request.context.get("follow_up_of")) or any(h in request.request.lower() for h in _DEEP_HINTS)

    def _langchain(self) -> bool:
        return self.engine.cfg.get("RESEARCH_PIPELINE", "legacy").strip().lower() == "langchain"

    def job_budget_s(self, cfg) -> float | None:
        return max(1.0, cfg.num("RESEARCH_JOB_TIMEOUT_S", 600)) if self._langchain() else None

    @property
    def timeout_s(self) -> float:
        """Room for deep research and then the quick search, so the fallback is never cut off."""
        return max(super().timeout_s, DEEP_TIMEOUT_S + QUICK_BUDGET_S)

    # ── transport ─────────────────────────────────────────────
    def _mcp_client(self) -> McpClient | None:
        if self.mcp is None:
            cmd = self.engine.cfg.get("EXA_MCP_CMD").split()
            if not cmd:
                return None
            key = self.engine.cfg.get("EXA_API_KEY")
            self.mcp = McpClient(cmd, env={"EXA_API_KEY": key} if key else None)
        return self.mcp

    async def _one(self, query: str, mcp: bool = True, call_timeout_s: float = CALL_TIMEOUT_S) -> dict:
        client = self._mcp_client() if mcp else None
        if client is not None:
            try:
                res = await client.call(EXA_TOOL, {"query": query, "numResults": 5}, timeout_s=call_timeout_s)
                text = result_text(res)
                if text and not res.get("isError"):
                    return {"source": "exa", "query": query, "text": text[:2400]}
                log.warning("exa via MCP returned %s; using web search",
                            "an error: " + text[:120] if res.get("isError") else "no text")
            except (McpError, OSError, TimeoutError) as e:
                log.warning("exa via MCP failed (%s: %s); using web search", type(e).__name__, str(e)[:120])
        low = query.lower()
        out, _card, _nav = await self.engine.tools.run("web_search", {
            "query": query, "news": any(w in low for w in _NEWS_WORDS),
            "local": any(w in low for w in _LOCAL_WORDS)})
        if out.get("error"):
            raise RuntimeError(out["error"])
        return {"source": "web_search", "query": query, "answer": out.get("answer", ""),
                "results": out.get("results", [])}

    # ── public API ────────────────────────────────────────────
    async def search(self, query: str) -> AgentResult:
        return await self.run(AgentRequest(query))

    async def execute(self, request: AgentRequest) -> tuple[dict, str]:
        query = request.request.strip()
        if not self._is_deep(request):
            hit = await self._one(query)
            return {"searches": [hit]}, self._brief(hit)
        deep_s = request.budget_s * JOB_DEEP_SHARE if request.is_job and request.budget_s else DEEP_TIMEOUT_S
        if self._langchain():
            slice_s = None
            if request.is_job and request.budget_s:
                slice_s = max(1.0, request.budget_s - (DEEP_TIMEOUT_S + QUICK_BUDGET_S + PIPELINE_RESERVE_MARGIN_S))
            if slice_s is not None and slice_s < MIN_PIPELINE_SLICE_S:
                log.warning("research pipeline slice is only %.0f s", slice_s)
            deadline = None if slice_s is None else time.monotonic() + slice_s
            try:
                return await asyncio.wait_for(self._pipeline(request, deadline), slice_s)
            except asyncio.CancelledError:
                raise
            except Exception as e:                                   # noqa: BLE001
                log.warning("research pipeline unavailable (%s); using the legacy deep path", type(e).__name__)
            deep_s = DEEP_TIMEOUT_S
        await request.report("Searching the web")
        try:
            return await asyncio.wait_for(self._deep(query, request), deep_s)
        except Exception as e:                                       # noqa: BLE001
            log.warning("deep research gave up (%s); answering from one web search", type(e).__name__)
        await request.report("Falling back to a quick search")
        hit = await self._one(query, mcp=False)                       # straight to Exa search, no MCP retry
        summary = f"{QUICK_NOTE} {self._brief(hit)}"
        brief = build_brief_from_hits(query, summary, [hit])
        return {"searches": [hit], "searches_run": 1, "degraded": True, "note": QUICK_NOTE, "brief": brief}, summary

    async def _pipeline_module(self):
        """Import the pipeline off the event loop; the first import takes seconds."""
        from . import lc

        if not await asyncio.to_thread(lc.available):
            raise RuntimeError("langchain is not installed")
        return await asyncio.to_thread(importlib.import_module, "cabin.agents.lc.pipeline")

    async def warm(self) -> None:
        try:
            await self._pipeline_module()
        except Exception as e:                                       # noqa: BLE001
            log.debug("pipeline warm-up skipped (%s)", type(e).__name__)

    async def _pipeline(self, request: AgentRequest, deadline: float | None = None) -> tuple[dict, str]:
        mod = await self._pipeline_module()
        return await mod.ResearchPipeline(self.engine).run(request, deadline=deadline)

    async def _deep(self, query: str, request: AgentRequest) -> tuple[dict, str]:
        topic = _clean_topic(query)
        custom = [str(x).strip() for x in (request.context.get("queries") or []) if str(x).strip()]
        if custom:
            plan = [(q, _SECTION_DEFAULTS[i] if i < len(_SECTION_DEFAULTS) else q)
                    for i, q in enumerate(custom[:MAX_DEEP_SEARCHES])]
        else:
            plan = [
                (topic, "Overview & Key Developments"),
                (f"{topic} specifications architecture details", "Technical Details"),
                (f"{topic} analysis impact competitors", "Context & Implications"),
            ][:MAX_DEEP_SEARCHES]
        call_s = JOB_CALL_TIMEOUT_S if request.is_job else CALL_TIMEOUT_S
        done = 0

        async def search(q: str, label: str):
            nonlocal done
            try:
                hit = await (self._one(q, call_timeout_s=call_s) if request.is_job else self._one(q))
                if isinstance(hit, dict):
                    hit = {**hit, "section_label": label}
                return hit
            finally:
                done += 1
                await request.report(f"Search {done} of {len(plan)} done")

        outcomes = await asyncio.gather(*(search(q, label) for q, label in plan), return_exceptions=True)
        hits = [o for o in outcomes if isinstance(o, dict)]
        if not hits:
            raise next(o for o in outcomes if isinstance(o, BaseException))
        await request.report("Writing the summary")
        synth = await self._synthesise_brief(topic, hits)
        if synth is not None:
            brief, summary = synth
        else:
            summary = await self._synthesise(topic, hits)
            brief = build_brief_from_hits(topic, summary, hits)
        return {"searches": hits, "searches_run": len(plan), "brief": brief}, summary

    async def _synthesise_brief(self, topic: str, hits: list[dict]) -> tuple[dict, str] | None:
        """Synthesise deduplicated sections & verified sources from search hits using a single JSON LLM pass."""
        try:
            client = self.llm()
        except RuntimeError:
            return None

        source_list: list[dict[str, str]] = []
        seen_src: set[str] = set()
        notes: list[str] = []
        for h in hits:
            for r in (h.get("results") or [])[:5]:
                if not isinstance(r, dict):
                    continue
                url = str(r.get("url") or "").strip()
                title = " ".join(str(r.get("title") or r.get("source") or url).split())
                key = (url.rstrip("/").lower() if url else title.lower())
                if not key or key in seen_src:
                    continue
                seen_src.add(key)
                sid = len(source_list) + 1
                if url:
                    source_list.append({"title": title or url, "url": url})
                else:
                    source_list.append({"title": title, "url": ""})
                snip = _clean_snippet(str(r.get("snippet") or ""), title)
                notes.append(f"[{sid}] {title} ({r.get('source') or 'web'}): {snip}")
            if not h.get("results") and (h.get("answer") or h.get("text")):
                txt = _clean_snippet(str(h.get("answer") or h.get("text")))
                if txt:
                    notes.append(f"[Note] {txt}")
        if not notes:
            return None

        sys_prompt = (
            "Write a structured research brief as JSON ONLY matching:\n"
            '{"title":"...","spoken":"2 short clear sentences for voice",'
            '"overview":"2-3 sentence executive summary",'
            '"sections":[{"heading":"Topic heading","claims":'
            '[{"text":"distinct concise factual bullet","status":"confirmed|single_source|conflicting",'
            '"source_ids":[1]}]}],"questions_to_ask":["short follow-up question"]}\n'
            "Rules: Do NOT repeat facts or claims across sections. Keep each bullet concise and distinct. "
            "Use ONLY facts and source_ids present in the provided notes."
        )
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": f"Topic: {topic}\n\nSources & Notes:\n" + "\n".join(notes[:12])},
        ]
        parts: list[str] = []
        try:
            async def _collect():
                async for kind, val in client.stream(messages):
                    if kind == "text":
                        parts.append(val)
            await asyncio.wait_for(_collect(), self.engine.cfg.num("RESEARCH_SYNTH_TIMEOUT_S", 90))
            m = re.search(r"\{.*\}", "".join(parts), re.DOTALL)
            parsed = json.loads(m.group(0)) if m else None
        except Exception as e:                                       # noqa: BLE001
            log.warning("structured brief synthesis failed (%s)", type(e).__name__)
            return None
        if not isinstance(parsed, dict) or not isinstance(parsed.get("sections"), list):
            return None

        seen_claims: set[str] = set()
        sections: list[dict] = []
        for sec in parsed["sections"]:
            if not isinstance(sec, dict):
                continue
            heading = " ".join(str(sec.get("heading") or "Findings").split())[:80]
            claims: list[dict] = []
            bullets: list[str] = []
            for c in sec.get("claims") or []:
                if not isinstance(c, dict):
                    continue
                txt = " ".join(str(c.get("text") or "").split())
                if not txt:
                    continue
                key = txt.lower()[:100]
                if key in seen_claims:
                    continue
                seen_claims.add(key)
                status = str(c.get("status") or "single_source")
                if status not in ("confirmed", "single_source", "conflicting", "unverified"):
                    status = "single_source"
                c_sources = []
                for idx in c.get("source_ids") or []:
                    if isinstance(idx, int) and 1 <= idx <= len(source_list) and source_list[idx - 1].get("url"):
                        c_sources.append(source_list[idx - 1])
                bullets.append(txt)
                claims.append({"text": txt, "status": status, "sources": c_sources})
            if claims:
                sections.append({"heading": heading, "bullets": bullets, "claims": claims, "confidence": "medium"})
        if not sections:
            return None

        real_sources = [s for s in source_list if s.get("url")]
        overview = " ".join(str(parsed.get("overview") or parsed.get("spoken") or "").split())
        spoken = " ".join(str(parsed.get("spoken") or overview).split())[:320]
        if not spoken:
            return None
        title = _clean_topic(str(parsed.get("title") or topic))
        questions = [str(q).strip() for q in (parsed.get("questions_to_ask") or []) if str(q).strip()][:3]
        brief = {
            "title": title,
            "overview": overview or spoken,
            "spoken": spoken,
            "sections": sections,
            "talking_points": [c["text"] for s in sections for c in s["claims"]][:5],
            "questions_to_ask": questions,
            "sources": real_sources,
            "not_covered": [],
        }
        return brief, spoken

    @staticmethod
    def _brief(hit: dict) -> str:
        if hit.get("answer"):
            return str(hit["answer"])[:400]
        if hit.get("results"):
            return "; ".join(str(r.get("title", "")) for r in hit["results"][:3])
        return str(hit.get("text", ""))[:400]

    async def _synthesise(self, query: str, hits: list[dict]) -> str:
        material = "\n\n".join(f"[{h['query']}] {self._brief(h)}" for h in hits)
        try:
            client = self.llm()
        except RuntimeError:
            return material[:600]
        messages = [
            {"role": "system", "content": "Answer in exactly two short sentences using only the notes given."},
            {"role": "user", "content": f"Question: {query}\n\nNotes:\n{material}"}]
        parts: list[str] = []
        try:
            async for kind, val in client.stream(messages):
                if kind == "text":
                    parts.append(val)
        except Exception as e:                                       # noqa: BLE001
            log.warning("synthesis failed: %s", type(e).__name__)
            return material[:600]
        return "".join(parts).strip() or material[:600]
