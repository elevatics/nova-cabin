"""Wires the presence monitor into the engine: UI map, prompt line, interval action and the cabin tool."""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from pathlib import Path

from ..wallet import data_dir
from .identity import F455Identity
from .monitor import PresenceMonitor, check_interval

log = logging.getLogger("presence")

PREFS_FILE = "presence_prefs.json"

LINE_PREFIX = "Cabin: "
TRACKER_RETRY_S = 30.0
CAMERA_RETRY_S = 30.0
CAMERA_OPEN_TIMEOUT_S = 5.0
CAMERA_WEDGED_S = 10.0
NO_FRAME_S = 3.0

TOOL = {"type": "function", "function": {
    "name": "cabin_presence_get",
    "description": "Who is in the driver's seat right now (empty, someone, driver, unknown), and since when.",
    "parameters": {"type": "object", "properties": {}}}}


def make_face_present(engine, clock=time.monotonic, closed=lambda: False, muted=lambda: False):
    """``async () -> bool | None``: is a face in the driver's area; None when there is no working camera.
    A tracker that gave up is restarted, at most once per ``TRACKER_RETRY_S``."""
    from ..vision.face_track import driver_face

    state = {"retry_at": 0.0, "camera_retry_at": 0.0, "reopen": None, "last": None, "none_since": None, "faces": 0}

    async def reopen(camera) -> bool:
        """Reopen the camera at most every ``CAMERA_RETRY_S``, off the loop and bounded; True once it is up."""
        pending = state["reopen"]
        if pending is not None and not pending.done():
            return False                                     # an earlier open is still wedged in the driver
        now = clock()
        if now < state["camera_retry_at"]:
            return False
        state["camera_retry_at"] = now + CAMERA_RETRY_S

        async def job() -> None:
            await asyncio.to_thread(camera.stop)
            await asyncio.to_thread(camera.start)
            if closed() or muted():                          # shut down or muted while the open was in flight
                await asyncio.to_thread(camera.stop)

        state["reopen"] = task = asyncio.ensure_future(job())
        done, _ = await asyncio.wait({task}, timeout=CAMERA_OPEN_TIMEOUT_S)
        if task not in done:
            return False
        state["none_since"] = None
        return bool(camera.ok) and not closed() and not muted()

    async def face_present() -> bool | None:
        if muted():
            state["faces"] = 0
            state["last"] = None
            state["none_since"] = None
            return None
        camera = getattr(engine, "camera", None)
        tracker = getattr(engine, "face_tracker", None)
        if camera is None or tracker is None:
            return None
        age = getattr(camera, "frame_age_s", lambda: None)()
        down = not camera.ok or (age is not None and age > CAMERA_WEDGED_S)
        if down and not await reopen(camera):
            return None
        if not tracker.ok:
            now = clock()
            if now >= state["retry_at"]:
                state["retry_at"] = now + TRACKER_RETRY_S
                await tracker.restart()
            if not tracker.ok:
                return None
        frame = await asyncio.to_thread(camera.latest)
        if frame is None:
            now = clock()
            if state["none_since"] is None:
                state["none_since"] = now
            if now - state["none_since"] > NO_FRAME_S:
                state["faces"] = 0
                return None                                  # a stalled stream is not a face: fall back to the F455
            return state["last"]
        state["none_since"] = None
        h, w = frame.shape[:2]
        faces = await tracker.faces(frame)
        state["faces"] = len(faces)
        found = driver_face(faces, w, h) is not None
        state["last"] = found
        return found

    def stats() -> dict:
        if muted():
            return {"faces": 0, "frame_age_ms": None}
        age = getattr(getattr(engine, "camera", None), "frame_age_s", lambda: None)()
        return {"faces": state["faces"], "frame_age_ms": None if age is None else int(age * 1000)}

    face_present.stats = stats
    return face_present


def profiles_by_face(engine):
    """``() -> {camera user id: profile}`` for every profile that has a face linked."""
    def build() -> dict[str, dict]:
        sheet = getattr(engine, "driver_sheet", None)
        profiles = getattr(sheet, "profiles", None)
        lookup = getattr(sheet, "_face_lookup", None)
        if profiles is None or lookup is None:
            return {}
        out: dict[str, dict] = {}
        for p in profiles.all():
            uid = lookup(p["face_id"]) if p.get("face_id") else None
            if uid:
                out[uid] = p
        return out

    return build


def ui_map(info: dict, recheck_min: int, f455: bool, camera_on: bool | None = None) -> dict:
    """``camera`` is the face-tracked view presence relies on; ``camera_on`` is whether the camera itself runs."""
    on = bool(info["camera"]) if camera_on is None else bool(camera_on)
    return {"state": info["state"], "name": info["name"], "since": info["since"], "recheck_min": recheck_min,
            "camera": bool(info["camera"]), "camera_on": on, "f455": f455}


def camera_powered(engine, muted: bool) -> bool:
    """The cabin camera is up and not switched off by the user, whether or not a face tracker reads it."""
    camera = getattr(engine, "camera", None)
    return not muted and camera is not None and bool(getattr(camera, "ok", False))


def prompt_line(info: dict) -> str:
    state, name = info["state"], info.get("name", "")
    if state == "unknown":
        return f"{LINE_PREFIX}an unrecognised person is in the driver's seat."
    if state not in ("driver", "someone") or not name:
        return ""
    secs = info.get("confirmed_s") or 0
    ago = "just now" if secs < 60 else f"{int(secs // 60)} min ago"
    who = f"driver {name}" if state == "driver" else name
    return f"{LINE_PREFIX}{who} present (confirmed {ago})."


def _prefs_path(engine) -> Path:
    base = getattr(getattr(getattr(engine, "payment", None), "bridge", None), "home", None)
    return (Path(base) if base else data_dir()) / PREFS_FILE


def _load_interval(engine) -> int:
    raw = (engine.cfg.get("PRESENCE_RECHECK_MIN", "") or "").strip()
    if raw:
        try:
            return check_interval(int(raw))
        except ValueError:
            pass
    try:
        saved = json.loads(_prefs_path(engine).read_text())
        return check_interval(int(saved.get("recheck_min")))
    except (OSError, ValueError, TypeError, AttributeError):
        return 10


def _save_interval(engine, minutes: int) -> None:
    path = _prefs_path(engine)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump({"recheck_min": int(minutes)}, f)
        os.replace(tmp, path)
    except OSError:
        log.debug("failed to save presence interval", exc_info=True)


async def _greeting_name(engine, monitor) -> str:
    uid = monitor.greeting_match()
    if not uid:
        return ""
    sheet = getattr(engine, "driver_sheet", None)
    consent = getattr(sheet, "consent", None)
    if not consent or not await asyncio.to_thread(consent.get, "face"):
        return ""
    info = monitor.info()
    if info["state"] == "driver":
        name = info["name"]
    elif info["state"] == "unknown":
        lookup = getattr(sheet, "greeting_name", None)
        name = await asyncio.to_thread(lookup, uid) if lookup else ""
    else:
        return ""
    if not name or monitor.greeting_match() != uid or monitor.state != info["state"]:
        return ""
    if not all(c.isalpha() or c in " .'-" for c in name):
        return ""
    return name


async def greet(engine, monitor, text: str) -> bool:
    words = " ".join(re.findall(r"\w+", text.casefold()))
    words = words.removeprefix("nova ")
    question = re.search(r"(?:^| )(?:can you recogni[sz]e me|do you recogni[sz]e me|do you know who i am)$", words)
    greeting = words[:question.start()].strip() if question else words
    match = re.fullmatch(r"(?:(?:hello|hey|hi)(?: there)? )?(good morning|good afternoon|good evening|hello|hi|hey)(?: there)?", greeting)
    if not match and (not question or greeting):
        return False
    name = await _greeting_name(engine, monitor)
    if name:
        line = f"{match[1].capitalize()}, {name}." if match else f"Yes, I recognize you, {name}."
    elif question:
        line = "I can't confirm who you are right now."
    else:
        return False
    engine.emit("reply", line)
    q = asyncio.Queue()
    q.put_nowait(line)
    q.put_nowait(None)
    try:
        await engine._speak_loop(q)
    except Exception:
        log.exception("could not speak greeting")
    return True


def install(engine) -> None:
    events = getattr(engine, "events", None)
    supervisor = getattr(engine, "supervisor", None)
    if events is None or supervisor is None:
        log.info("presence needs the event bus and supervisor; skipped")
        return
    minutes = _load_interval(engine)
    identity = F455Identity(engine)
    holder: dict = {"camera_muted": False}
    toggle_lock = asyncio.Lock()

    def f455() -> bool:
        return identity.available is not False

    def powered() -> bool:
        return camera_powered(engine, holder.get("camera_muted", False))

    def publish() -> None:
        mon = holder["monitor"]
        info = mon.info()
        holder["camera_on"] = powered()
        engine.emit("presence", ui_map(info, mon.recheck_min, f455(), holder["camera_on"]))
        extra = engine.system_extra
        extra[:] = [t for t in extra if not t.startswith(LINE_PREFIX)]
        line = prompt_line(info)
        if info["state"] in ("driver", "someone") and info.get("name"):
            line = LINE_PREFIX + "verified occupant present."
        if info["state"] == "unknown" and mon.greeting_match():
            line = LINE_PREFIX + "enrolled face present, no linked driver session."
        if line:
            extra.append(line)

    tracked = make_face_present(
        engine, closed=lambda: holder.get("closed", False), muted=lambda: holder.get("camera_muted", False))

    async def face_present():
        present = await tracked()
        if "monitor" in holder and holder.get("camera_on") is not None and powered() != holder["camera_on"]:
            publish()                                    # the camera came up or dropped without a tracker change
        return present

    face_present.stats = getattr(tracked, "stats", None)
    monitor = PresenceMonitor(events, face_present, identity, profiles_by_face(engine),
                              recheck_min=minutes, on_change=publish, stats=face_present.stats)
    holder["monitor"] = monitor
    engine.presence = monitor
    if hasattr(engine, "intercepts"):
        engine.intercepts.append(lambda text: greet(engine, monitor, text))

    async def run() -> None:
        tracker = getattr(engine, "face_tracker", None)
        if tracker is not None:
            await tracker.start()
        publish()
        await monitor.run()

    async def set_interval(payload: dict) -> None:
        try:
            minutes = check_interval(int((payload or {}).get("minutes")))
        except (TypeError, ValueError):
            engine.emit("toast", "Presence re-check can be 5, 10 or 15 minutes")
            return
        monitor.set_interval(minutes)
        _save_interval(engine, minutes)
        engine.emit("toast", f"Presence re-check every {minutes} min")

    async def toggle_camera(payload: dict) -> None:
        async with toggle_lock:
            p = payload or {}
            want_on = bool(p["enabled"]) if "enabled" in p else not powered()
            camera = getattr(engine, "camera", None)
            if not want_on:
                holder["camera_muted"] = True
                if camera is not None:
                    camera.muted = True
                monitor.set_camera_muted(True)
                if camera is not None:
                    await asyncio.to_thread(camera.stop)
                log.info("presence camera=off (user toggle)")
                engine.emit("toast", "Cabin camera off")
            else:
                holder["camera_muted"] = False
                if camera is not None:
                    camera.muted = False
                    try:
                        await asyncio.wait_for(asyncio.to_thread(camera.start), CAMERA_OPEN_TIMEOUT_S)
                    except TimeoutError:
                        log.warning("camera start timed out on toggle")
                monitor.set_camera_muted(False)
                if camera is not None and camera.ok:
                    monitor.camera = True
                    publish()
                    log.info("presence camera=on (user toggle)")
                    engine.emit("toast", "Cabin camera on")
                else:
                    publish()
                    engine.emit("toast", "Cabin camera unavailable")

    async def cabin_presence_get(**_args):
        info = monitor.info()
        return {"state": info["state"], "name": info["name"], "since": info["since"],
                "camera": info["camera"], "camera_on": powered(), "f455": f455()}, None, None

    async def close() -> None:
        holder["closed"] = True
        monitor.stop()
        engine.system_extra[:] = [t for t in engine.system_extra if not t.startswith(LINE_PREFIX)]

    supervisor.add("presence", run, restart="transient")
    engine.action_handlers["presence_interval"] = set_interval
    engine.action_handlers["camera_toggle"] = toggle_camera
    engine.tools.extend([TOOL], {"cabin_presence_get": cabin_presence_get},
                        {"cabin_presence_get": "Checking the cabin"})
    closers = getattr(engine, "closers", None)
    if closers is not None:
        closers.append(close)
