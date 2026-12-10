"""Installs camera, SCRFD face tracker, debounced DMS loop, HailoVlm, and ``cabin_scene_ask``."""
from __future__ import annotations

import logging
import os

import httpx

from .camera import Camera
from .dms import DmsLoop, HailoDmsModels
from .face_track import HailoFaceTracker
from .vlm import DEFAULT_IDLE_S, QUESTIONS, make_vlm

log = logging.getLogger("vision")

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
    camera = Camera(cfg=engine.cfg)
    camera.start()
    if not camera.ok:
        return
    engine.camera = camera
    tracker = HailoFaceTracker()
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

    tools = getattr(engine, "tools", None)
    if tools is not None:
        async def cabin_scene_ask(question_id: str, question: str | None = None):
            if not camera.ok:
                return {"error": "cabin camera unavailable"}, None, None
            frame = camera.latest()
            if frame is None:
                return {"error": "no camera frame available"}, None, None
            try:
                label = await vlm.ask(frame, question_id, free_text=question)
            except (ValueError, FileNotFoundError, ImportError, RuntimeError, TimeoutError, httpx.HTTPError) as exc:
                return {"error": str(exc)}, None, None
            return {"question_id": question_id, "label": label}, None, None

        tools.extend([SCENE_TOOL], {"cabin_scene_ask": cabin_scene_ask},
                     {"cabin_scene_ask": "Looking at the cabin"})

    async def close() -> None:
        if dms_loop is not None:
            dms_loop.stop()
        try:
            await vlm.close()
        finally:
            try:
                camera.stop()
            finally:
                await tracker.stop()

    closers = getattr(engine, "closers", None)
    if closers is not None:
        closers.append(close)
