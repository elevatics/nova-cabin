"""Installs camera, SCRFD face tracker, debounced DMS loop, HailoVlm, and ``cabin_scene_ask``."""
from __future__ import annotations

import asyncio
import datetime as dt
import logging
import os

import httpx
import numpy as np
from PIL import Image

from .camera import Camera
from .dms import DmsLoop, HailoDmsModels
from .face_track import HailoFaceTracker, detector_factory
from .vlm import DEFAULT_IDLE_S, QUESTIONS, make_vlm

log = logging.getLogger("vision")

CAMERA_UNAVAILABLE = "cabin camera unavailable"

SCENE_TOOL = {
    "type": "function",
    "function": {
        "name": "cabin_scene_ask",
        "description": "Ask the on-device cabin vision model about the seats or what the driver is holding.",
        "parameters": {
            "type": "object",
            "properties": {
                "question_id": {
                    "type": "string",
                    "enum": [*QUESTIONS.keys(), "free"],
                    "description": "Canned scene question id, or 'free' only when parked (< 2 km/h).",
                },
                "question": {
                    "type": "string",
                    "description": "Free-text scene question when question_id is 'free' and parked.",
                },
            },
            "required": ["question_id"],
        },
    },
}

SNAPSHOT_REMEMBER_TOOL = {
    "type": "function",
    "function": {
        "name": "cabin_snapshot_remember",
        "description": (
            "Explicitly capture and remember a cabin camera snapshot only when the driver asks to save or "
            "remember what is visible right now (e.g. 'remember this receipt/item/photo'). Never call passively."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "note": {"type": "string", "description": "Driver's note or context for the snapshot"},
                "question": {"type": "string", "description": "Optional question for the VLM caption"},
            },
            "required": [],
        },
    },
}


def _cfg_float(engine, key: str, default: float) -> float:
    raw = os.environ.get(key) or engine.cfg.get(key, "") or ""
    try:
        return float(raw) if str(raw).strip() else default
    except ValueError:
        return default


def _cfg_str(engine, key: str, default: str) -> str:
    raw = os.environ.get(key) or engine.cfg.get(key, "") or default
    return str(raw).strip() or default


def install(engine) -> None:
    if (engine.cfg.get("VISION", "on") or "on").strip().lower() == "off":
        return
    try:
        camera = Camera(cfg=engine.cfg)
    except TypeError:
        camera = Camera()
    camera.start()
    engine.camera = camera
    mode = engine.cfg.get("FACE_TRACKER", "")
    factory = detector_factory(mode or None)
    url = engine.cfg.get("SCRFD_URL", "")
    if url and mode.lower() in ("", "auto", "onnx"):
        from .remote_scrfd import RemoteDetector
        factory = lambda: RemoteDetector(url)
    tracker = HailoFaceTracker(factory)
    engine.face_tracker = tracker

    events = getattr(engine, "events", None)
    supervisor = getattr(engine, "supervisor", None)

    def speed_kmh() -> float:
        return float(getattr(getattr(engine, "vehicle", None), "speed_mps", 0.0) or 0.0) * 3.6

    vlm = make_vlm(
        engine.cfg,
        bus=events,
        speed_kmh=speed_kmh,
        idle_s=_cfg_float(engine, "VLM_IDLE_S", DEFAULT_IDLE_S),
    )
    engine.vlm = vlm

    dms_loop: DmsLoop | None = None
    if events is not None and supervisor is not None:
        dms_loop = DmsLoop(camera, tracker, events, hz=_cfg_float(engine, "DMS_HZ", 1.0),
                           detector=HailoDmsModels())
        engine.dms = dms_loop
        supervisor.add("dms", dms_loop.run, restart="transient")

    restart_lock: asyncio.Lock | None = None

    async def live_frame():
        """The newest full-resolution frame; a camera that was down is restarted first, unless the user muted it."""
        nonlocal restart_lock
        if getattr(camera, "muted", False):
            return None
        if not camera.ok:
            if restart_lock is None:
                restart_lock = asyncio.Lock()
            async with restart_lock:
                if not camera.ok and not getattr(camera, "muted", False):
                    await asyncio.to_thread(camera.stop)
                    await asyncio.to_thread(camera.start)
        if getattr(camera, "muted", False):
            if camera.ok:                                # muted while it was restarting
                await asyncio.to_thread(camera.stop)
            return None
        if not camera.ok:
            return None
        return await asyncio.to_thread(camera.latest)

    engine.live_frame = live_frame

    tools = getattr(engine, "tools", None)
    if tools is not None:
        async def cabin_scene_ask(question_id: str, question: str | None = None):
            frame = await live_frame()
            if frame is None:
                return {"error": CAMERA_UNAVAILABLE}, None, None
            try:
                label = await vlm.ask(frame, question_id, free_text=question)
            except (ValueError, FileNotFoundError, ImportError, RuntimeError, TimeoutError, httpx.HTTPError) as exc:
                return {"error": str(exc)}, None, None
            return {"question_id": question_id, "label": label}, None, None

        async def cabin_snapshot_remember(note: str = "", question: str = ""):
            frame = await live_frame()
            if frame is None:
                return {"error": CAMERA_UNAVAILABLE}, None, None

            # Caption via VLM (falls back to canned seat_items prompt if vehicle is moving)
            q_txt = (question or "").strip() or "Describe the objects or items visible in the cabin concisely."
            try:
                caption = await vlm.ask(frame, "free", free_text=q_txt)
            except ValueError:
                try:
                    caption = await vlm.ask(frame, "seat_items")
                except (ValueError, FileNotFoundError, ImportError, RuntimeError, TimeoutError, httpx.HTTPError) as exc:
                    return {"error": str(exc)}, None, None
            except (FileNotFoundError, ImportError, RuntimeError, TimeoutError, httpx.HTTPError) as exc:
                return {"error": str(exc)}, None, None

            mem = getattr(engine, "memory", None)
            if mem is not None and getattr(mem, "md_sync", None) is not None:
                snap_dir = mem.md_sync.snapshots_dir
            else:
                from ..wallet import data_dir
                snap_dir = data_dir() / "memory" / "driver" / "snapshots"
            snap_dir.mkdir(parents=True, exist_ok=True)
            fname = f"snap-{dt.datetime.now(dt.UTC).strftime('%Y%m%d-%H%M%S')}.jpg"
            snap_path = snap_dir / fname

            def _save_jpeg() -> None:
                arr = np.asarray(frame)
                if arr.dtype != np.uint8:
                    arr = np.clip(arr, 0, 255).astype(np.uint8)
                Image.fromarray(arr, mode="RGB").save(snap_path, format="JPEG", quality=88)

            await asyncio.to_thread(_save_jpeg)
            clean_note = " ".join(str(note or "").split()).strip()
            fact_text = f"{clean_note} — {caption}".strip(" —") if clean_note else caption
            saved_info: dict = {"saved": True, "path": str(snap_path), "caption": caption, "note": clean_note}
            if mem is not None and hasattr(mem, "remember_markdown"):
                rec = await mem.remember_markdown(
                    fact_text,
                    category="snapshot",
                    subject=fname,
                    source="vision_snapshot",
                )
                saved_info["memory"] = rec
            return saved_info, None, None

        tools.extend(
            [SCENE_TOOL, SNAPSHOT_REMEMBER_TOOL],
            {"cabin_scene_ask": cabin_scene_ask, "cabin_snapshot_remember": cabin_snapshot_remember},
            {"cabin_scene_ask": "Looking at the cabin", "cabin_snapshot_remember": "Saving cabin snapshot"},
        )

    async def close() -> None:
        if dms_loop is not None:
            dms_loop.stop()
        try:
            await vlm.close()
        finally:
            try:
                camera.muted = True
                camera.stop()
                # Allow an in-flight frame fetch and all three stop attempts to finish.
                if await asyncio.to_thread(camera.flush_remote_power, 8.0) is False:
                    log.warning("remote camera stop not acknowledged during shutdown")
            finally:
                await tracker.stop()

    closers = getattr(engine, "closers", None)
    if closers is not None:
        closers.append(close)
