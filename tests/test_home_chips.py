import asyncio
from datetime import datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from aio_helper import aio

from cabin.home import chips as chips_mod
from cabin.home.chips import HomeState, build_chips, handle_chip, home_state
from cabin.home.news import NewsPicker
from cabin.locale import Locale

LOC = Locale(ZoneInfo("America/Chicago"), True, "USD")
TUE = datetime(2026, 11, 24, 9, 0)
FRI = datetime(2026, 11, 27, 13, 0)


class Search:
    def __init__(self):
        self.calls = []

    async def run(self, query, n=5, news=False):
        self.calls.append((query, n, news))
        return {"results": [{"title": "TSMC 2nm yields are up sharply across all fabs this quarter"}]}


class Profile:
    def __init__(self, interests):
        self.interests = interests

    def load(self):
        return SimpleNamespace(interests=self.interests)


class Jobs:
    def __init__(self, jobs=None):
        self.jobs, self.started, self.on_finish, self.agents = jobs or {}, [], [], {"research": SimpleNamespace(name="research")}

    def agent(self, name):
        return self.agents.get(name)

    async def start(self, agent, request):
        self.started.append((agent.name, request.request, request.context))

    def card(self, job):
        return {"kind": "job", "job_id": job.id}


def make(interests=("chips", "ai"), jobs=None, brief_items=0, precip=False):
    emitted = []
    eng = SimpleNamespace(
        locale=LOC, search=Search(), memory=SimpleNamespace(profile=Profile(list(interests)), session=None, store=None),
        agent_jobs=jobs if jobs is not None else Jobs(), cfg=SimpleNamespace(num=lambda k, d=0: d),
        day_brief=SimpleNamespace(summary=lambda pid: (brief_items, "10:00") if brief_items and pid == "alex" else None),
        vehicle=SimpleNamespace(place="Austin", seat_heat=0, snapshot=lambda: {"seat_heat": 2}),
        emit=lambda k, v: emitted.append((k, v)), emitted=emitted, submitted=[], submit_text=lambda t: None)
    eng.home = HomeState()
    if precip:
        eng.home.weather = {"precip": "rain", "at": TUE}
    return eng


def ids(chips):
    return [c["id"] for c in chips]


@aio
async def test_chips_max_four_and_order():
    held = SimpleNamespace(id="j1", agent="research", request="tractor brief", question="Which model?",
                           finished=False)
    eng = make(jobs=Jobs({"j1": held}), brief_items=3, precip=True)
    chips = await build_chips(eng, "alex", FRI)
    assert ids(chips) == ["day_brief", "comfort", "resume", "news"]
    assert chips[0]["label"] == "3 things before 10:00"
    assert chips[2]["label"] == "Continue: tractor brief"


@aio
async def test_unknown_driver_gets_no_personal_chips():
    eng = make(brief_items=3, precip=True)
    assert ids(await build_chips(eng, None, FRI)) == ["comfort", "weekend"]
    state = await home_state(eng, None, "Alex", FRI)
    assert state["greeting"] == "Good afternoon"
    assert eng.search.calls == []


@aio
async def test_weekend_chip_only_fri_to_sun():
    eng = make(interests=())
    assert "weekend" in ids(await build_chips(eng, "alex", FRI))
    assert "weekend" in ids(await build_chips(eng, "alex", datetime(2026, 11, 29, 8, 0)))
    assert "weekend" not in ids(await build_chips(eng, "alex", datetime(2026, 11, 27, 11, 59)))
    assert "weekend" not in ids(await build_chips(eng, "alex", datetime(2026, 11, 30, 8, 0)))


@aio
async def test_news_chip_uses_interest_and_caches():
    now = [0.0]
    eng = make(interests=("chips", "ai"))
    eng.home.news = NewsPicker(clock=lambda: now[0])
    first = await build_chips(eng, "alex", TUE)
    again = await build_chips(eng, "alex", TUE)
    assert eng.search.calls == [("chips news", 3, True)]
    label = first[0]["label"]
    assert label == again[0]["label"] and len(label) <= 40 and label.startswith("TSMC 2nm yields")
    now[0] = 2 * 3600 + 1
    await build_chips(eng, "alex", TUE)
    assert eng.search.calls[-1] == ("ai news", 3, True)                  # round-robin to the next interest


@aio
async def test_no_fetch_never_hits_the_network():
    eng = make()
    assert ids(await build_chips(eng, "alex", TUE, fetch=False)) == []
    assert eng.search.calls == []


@aio
async def test_chip_handlers_dispatch():
    held = SimpleNamespace(id="j1", agent="research", request="tractor brief", question="Which?", finished=False)
    jobs = Jobs({"j1": held})
    eng = make(jobs=jobs)
    played, climate = [], []

    async def play(pid, reason="arrival"):
        played.append((pid, reason))

    async def t_set_climate(**kw):
        climate.append(kw)

    eng.day_brief.play = play
    eng.tools = SimpleNamespace(t_set_climate=t_set_climate)
    await build_chips(eng, "alex", TUE)                                    # caches the headline

    await handle_chip(eng, "day_brief", "alex")
    assert played == [("alex", "asked")]

    await handle_chip(eng, "news", "alex")
    assert jobs.started[-1][1].startswith("Brief me on: TSMC 2nm yields")

    await handle_chip(eng, "weekend", "alex")
    assert jobs.started[-1][1].startswith("Weekend plan within 30 miles of Austin:")
    assert jobs.started[-1][1].endswith("Cite sources; give drive times.")

    await handle_chip(eng, "resume", "alex")
    assert ("card", {"kind": "job", "job_id": "j1"}) in eng.emitted

    await handle_chip(eng, "comfort", "alex")
    assert climate == [{"seat_heat": 2}]
    assert any(k == "toast" for k, _ in eng.emitted)


@aio
async def test_day_brief_chip_needs_a_confirmed_driver():
    eng = make()
    await handle_chip(eng, "day_brief", None)
    assert eng.emitted[-1][0] == "toast"


def test_weekend_request_metric():
    eng = make()
    eng.locale = Locale(ZoneInfo("Asia/Kolkata"), False, "INR")
    assert "within 50 km of Austin" in chips_mod.weekend_request(eng)


@aio
async def test_plugin_emits_home_and_skips_without_bus():
    from cabin.events import EventBus
    from cabin.home import plugin

    bare = SimpleNamespace()
    plugin.install(bare)
    assert not hasattr(bare, "home")

    sup = SimpleNamespace(added={})
    sup.add = lambda name, fn, restart="permanent": sup.added.__setitem__(name, fn)
    eng = make()
    eng.events, eng.supervisor, eng.action_handlers, eng.closers = EventBus(), sup, {}, []
    seen = {"state": "driver", "pid": "alex", "name": "Alex"}
    eng.presence = SimpleNamespace(info=lambda: dict(seen))
    eng.tools = SimpleNamespace(located=False)
    plugin.install(eng)
    assert "home_chip" in eng.action_handlers and "home" in sup.added
    task = asyncio.ensure_future(sup.added["home"]())
    for _ in range(20):
        await asyncio.sleep(0.01)
        if any(k == "home" for k, _ in eng.emitted):
            break
    seen.update(state="empty", pid=None, name="")
    eng.events.publish("presence.left", {"pid": None, "absent_s": 5})
    await asyncio.sleep(0.05)
    homes = [v for k, v in eng.emitted if k == "home"]
    assert homes[0]["greeting"].endswith(", Alex") and homes[-1]["greeting"] in (
        "Good morning", "Good afternoon", "Good evening", "Working late", "Late night drive")
    await eng.closers[0]()
    task.cancel()


def _brief(n_items):
    from datetime import timedelta

    tz = ZoneInfo("America/Chicago")

    from cabin.brief.compose import Line
    from cabin.brief.day import DayBrief, Run
    from cabin.brief.items import Item

    now = datetime.now(tz)
    items = [Item(f"m{i}", "gmail", "mail", when=now - timedelta(hours=9)) for i in range(n_items)]
    items.append(Item("c1", "calendar", "late", when=now + timedelta(hours=5)))
    items.append(Item("c2", "calendar", "soon", when=now + timedelta(hours=2)))
    items.append(Item("c0", "calendar", "past", when=now - timedelta(hours=1)))
    lines = [Line(i.id, i.title, "normal") for i in items]
    eng = SimpleNamespace(locale=Locale(tz, True, "USD"))
    brief = DayBrief(eng)
    brief._runs["alex"] = Run(items, {}, lines, 0.0)
    return brief, now + timedelta(hours=2)


def test_summary_counts_spoken_lines_and_first_future_time():
    brief, _ = _brief(20)
    count, first = brief.summary("alex")
    assert count == 5
    assert first is None                                              # the five spoken lines are all mail
    assert brief.summary("other") is None and brief.summary(None) is None


def test_summary_skips_past_and_mail_times():
    brief, soon = _brief(0)
    count, first = brief.summary("alex")
    assert count == 3 and first == soon.strftime("%H:%M")


@aio
async def test_plugin_subscribes_once_and_day_brief_tap_does_not_block():
    from cabin.events import EventBus
    from cabin.home import plugin

    sup = SimpleNamespace(added={})
    sup.add = lambda name, fn, restart="permanent": sup.added.__setitem__(name, fn)
    eng = make()
    eng.events, eng.supervisor, eng.action_handlers, eng.closers = EventBus(), sup, {}, []
    eng.presence = SimpleNamespace(info=lambda: {"state": "driver", "pid": "alex", "name": "Alex"})
    eng.tools = SimpleNamespace(located=False)
    gate = asyncio.Event()

    async def play(pid, reason="arrival"):
        await gate.wait()

    eng.day_brief.play = play
    plugin.install(eng)
    for _ in range(2):                                                   # a supervised restart reuses the queue
        task = asyncio.ensure_future(sup.added["home"]())
        await asyncio.sleep(0.05)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    assert len(eng.events._subs) == 1 and len(eng.agent_jobs.on_finish) == 1
    await asyncio.wait_for(eng.action_handlers["home_chip"]({"id": "day_brief"}), 1.0)
    gate.set()
    await eng.closers[0]()


def test_resume_topic_honours_the_older_hours_key():
    import time
    from cabin.config import Settings
    from cabin.home.chips import _memory_topic
    sess = SimpleNamespace(id=1, updated_at=time.time() - 2 * 3600)
    store = SimpleNamespace(summary=lambda sid: "tractor brief")
    eng = SimpleNamespace(memory=SimpleNamespace(session=sess, store=store))
    eng.cfg = Settings({"MEMORY_RESUME_HOURS": "4"})
    assert _memory_topic(eng) == "tractor brief"
    eng.cfg = Settings({})
    assert _memory_topic(eng) == ""
