"""The suggestion chips on the home screen and what a tap does."""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime

from ..memory import resume_window_s
from .comfort import warm_seat
from .greeting import greeting, is_weekend, prompt_line
from .news import NewsPicker

log = logging.getLogger("home.chips")

MAX_CHIPS = 4
LABEL_CHARS = 28
WEEKEND_MILES = 30
WEEKEND_KM = 50
WEEKEND_TEMPLATE = (
    "Weekend plan within {range} {units} of {city}: newly opened well-reviewed restaurants and cafes, "
    "films showing now with reviews, parks and outdoor or adventure spots, and the weekend weather. "
    "Cite sources; give drive times.")


@dataclass
class HomeState:
    weather: dict | None = None                       # {"precip", "at"} while rain or snow is due
    news: NewsPicker = field(default_factory=NewsPicker)


def _state(engine) -> HomeState:
    home = getattr(engine, "home", None)
    if home is None:
        home = HomeState()
        engine.home = home
    return home


def brief_info(engine, pid: str | None) -> tuple[int, str | None]:
    """Spoken-line count and first upcoming time of the Day Brief already in memory; never starts a fetch."""
    brief = getattr(engine, "day_brief", None)
    found = brief.summary(pid) if brief is not None and pid else None
    return found or (0, None)


def held_job(engine):
    """The most recent research job waiting on the driver at a checkpoint."""
    jobs = getattr(engine, "agent_jobs", None)
    held = [j for j in (getattr(jobs, "jobs", None) or {}).values()
            if getattr(j, "agent", "") == "research" and not j.finished and getattr(j, "question", "")]
    return held[-1] if held else None


def _memory_topic(engine) -> str:
    memory = getattr(engine, "memory", None)
    session, store = getattr(memory, "session", None), getattr(memory, "store", None)
    if session is None or store is None:
        return ""
    if time.time() - session.updated_at > resume_window_s(engine.cfg):
        return ""
    try:
        return " ".join(str(store.summary(session.id) or "").split())
    except Exception as exc:                                         # noqa: BLE001
        log.debug("memory topic unavailable (%s)", type(exc).__name__)
        return ""


async def resume_target(engine) -> tuple[str, str, str] | None:
    """``(kind, ref, topic)`` for the resume chip: a held job, else the last conversation."""
    job = held_job(engine)
    if job is not None:
        return "job", job.id, job.request
    topic = await asyncio.to_thread(_memory_topic, engine)
    return ("memory", "", topic) if topic else None


def _cut(text: str, n: int = LABEL_CHARS) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[:n].rstrip() + "…"


async def build_chips(engine, pid: str | None, now: datetime, *, fetch: bool = True) -> list[dict]:
    """At most four chips in priority order. Profile-driven chips need a confirmed ``pid``."""
    home = _state(engine)
    chips: list[dict] = []
    if pid:
        count, first = brief_info(engine, pid)
        if count:
            label = f"{count} things before {first}" if first else f"{count} things today"
            chips.append({"id": "day_brief", "label": label, "icon": "calendar"})
    if home.weather and home.weather.get("precip"):
        chips.append({"id": "comfort", "label": "Warm my seat", "icon": "seat"})
    if pid:
        target = await resume_target(engine)
        if target is not None:
            chips.append({"id": "resume", "label": f"Continue: {_cut(target[2])}", "icon": "history"})
        title = await home.news.headline(engine, pid, fetch)
        if title:
            chips.append({"id": "news", "label": title, "icon": "news"})
    if is_weekend(now):
        chips.append({"id": "weekend", "label": "Plan this weekend", "icon": "map"})
    return chips[:MAX_CHIPS]


async def home_state(engine, pid: str | None, name: str | None, now: datetime, *, fetch: bool = True) -> dict:
    home = _state(engine)
    chips = await build_chips(engine, pid, now, fetch=fetch)
    count, first = brief_info(engine, pid)
    prompt = prompt_line(now, home.weather, count or None, is_weekend(now), first)
    return {"greeting": greeting(now, name if pid else None), "prompt": prompt, "chips": chips}


# ── taps ──
async def _research(engine, request: str) -> bool:
    from ..agents.base import AgentRequest
    jobs = getattr(engine, "agent_jobs", None)
    agent = jobs.agent("research") if jobs is not None else None
    if agent is None:
        engine.emit("toast", "Research isn't available right now")
        return False
    await jobs.start(agent, AgentRequest(request, {"deep": True}))
    return True


def weekend_request(engine) -> str:
    imperial = engine.locale.imperial
    city = (getattr(engine.vehicle, "place", "") or "").strip() or "here"
    return WEEKEND_TEMPLATE.format(range=WEEKEND_MILES if imperial else WEEKEND_KM,
                                   units="miles" if imperial else "km", city=city)


async def handle_chip(engine, chip_id: str, pid: str | None) -> None:
    """Run a tapped chip. A tap on the comfort chip is the consent for the seat heater."""
    home = _state(engine)
    if chip_id == "day_brief":
        brief = getattr(engine, "day_brief", None)
        if brief is None or not pid:
            engine.emit("toast", "I need to know who's driving first")
            return
        await brief.play(pid, reason="asked")
    elif chip_id == "news":
        if pid:
            title = (home.news.full_cached(pid) if hasattr(home.news, "full_cached") else None) or home.news.cached(pid)
            if title:
                await _research(engine, f"Brief me on: {title}")
    elif chip_id == "resume":
        target = await resume_target(engine)
        if target is None:
            return
        kind, ref, topic = target
        if kind == "job":
            jobs, job = engine.agent_jobs, engine.agent_jobs.jobs.get(ref)
            if job is not None:
                card = jobs.card(job)
                engine.last_card = card
                engine.emit("card", card)
        else:
            engine.submit_text(f"Let's continue where we left off: {topic}")
    elif chip_id == "weekend":
        await _research(engine, weekend_request(engine))
    elif chip_id == "comfort":
        await warm_seat(engine)
    else:
        log.info("unknown home chip %s", str(chip_id)[:20])
