"""One F455 identity check, run off the event loop and never while the camera is needed for something else."""
from __future__ import annotations

import asyncio
import inspect
import logging
from dataclasses import dataclass

log = logging.getLogger("presence.identity")

IDLE_STAGES = ("", "idle", "done")


@dataclass(frozen=True)
class IdResult:
    matched: bool
    user_id: str | None
    spoof: bool
    available: bool
    status: str = ""                 # the camera's own status word (Success, Timeout, NoFaceDetected, ...)


UNAVAILABLE = IdResult(False, None, False, False)


class F455Identity:
    """Asks the F455 who is in front of it. Presence never authorises anything; this only names a profile."""

    def __init__(self, engine) -> None:
        self.engine = engine
        self.available: bool | None = None          # last result of a real scan; None until one ran

    def _busy(self) -> bool:
        """True while a checkout, the phone-change gate or a face enrollment owns the camera."""
        engine = self.engine
        if getattr(getattr(engine, "payment", None), "co", None) is not None:
            return True
        sheet = getattr(engine, "driver_sheet", None)
        gate = getattr(sheet, "change", None) or getattr(sheet, "phone", None)
        if str(getattr(gate, "stage", "") or "") not in IDLE_STAGES:
            return True
        face = getattr(sheet, "face", None)
        try:
            return bool(face is not None and (face.state() or {}).get("busy"))
        except Exception:  # noqa: BLE001
            return False

    async def check(self, timeout_s: float = 3.0) -> IdResult:
        if self._busy():
            return UNAVAILABLE
        bridge = getattr(getattr(self.engine, "payment", None), "bridge", None)
        face_client = getattr(bridge, "face_client", None)
        if face_client is None:
            return UNAVAILABLE
        try:
            client = await asyncio.to_thread(face_client)
        except Exception:
            log.debug("face client unavailable", exc_info=True)
            client = None
        if client is None or self._busy():
            return UNAVAILABLE
        try:
            res = await asyncio.wait_for(asyncio.to_thread(client.authenticate, timeout_s), timeout_s + 2.0)
            if inspect.isawaitable(res):
                res = await asyncio.wait_for(res, timeout_s + 2.0)
        except Exception:
            log.debug("F455 presence check failed", exc_info=True)
            self.available = False
            return UNAVAILABLE
        self.available = bool(res.available)
        if getattr(res, "status", "") != "Busy":                     # a Busy scan never ran: the card is not ours
            self._release_preview(client)
        spoof = bool(res.spoof_detected)
        return IdResult(bool(res.matched) and not spoof, res.user_id if res.matched else None, spoof,
                        bool(res.available), str(getattr(res, "status", "") or ""))

    @staticmethod
    def _release_preview(client) -> None:
        """A scan with no checkout card behind it must not leave the preview hub scanning or holding a frame."""
        hub = getattr(client, "hub", None)
        try:
            if hub is not None:
                hub.reset()
        except Exception:
            log.debug("preview reset failed", exc_info=True)
