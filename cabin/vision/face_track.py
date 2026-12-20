"""Face tracking on one worker thread with bounded latency and self-healing; Hailo or ONNX Runtime detector."""
from __future__ import annotations

import asyncio
import logging
import os
import sys
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor

from .scrfd import Face, Scrfd

log = logging.getLogger("vision.face_track")

CALL_TIMEOUT_S = 1.5
MAX_ERRORS = 3
CLOSE_TIMEOUT_S = 2.0
RECOVERED_AFTER = 20


def driver_roi(raw: str | None = None) -> tuple[float, float]:
    text = raw if raw is not None else os.environ.get("DRIVER_ROI", "0.0,1.0")
    try:
        x0, x1 = (float(p) for p in text.split(","))
    except ValueError:
        return (0.0, 1.0)
    return (x0, x1) if 0.0 <= x0 < x1 <= 1.0 else (0.0, 1.0)


def driver_face(faces: list[Face], w: int, h: int, roi: tuple[float, float] | None = None) -> Face | None:
    x0, x1 = roi if roi is not None else driver_roi()
    inside = [f for f in faces if x0 <= (f.box[0] + f.box[2]) / 2 / max(w, 1) <= x1]
    return max(inside, key=lambda f: (f.box[2] - f.box[0]) * (f.box[3] - f.box[1]), default=None)


def _tracker_off() -> object:
    raise ImportError("face tracker switched off (FACE_TRACKER=off)")


def detector_factory(choice: str | None = None) -> Callable[[], object]:
    """``FACE_TRACKER``: ``hailo``, ``onnx``, ``off``, or ``auto`` (Hailo when HailoRT is installed, else ONNX)."""
    raw = (choice if choice is not None else os.environ.get("FACE_TRACKER", "auto")).strip().lower() or "auto"
    if raw == "off":
        return _tracker_off
    if raw == "auto":
        import importlib.util

        raw = "hailo" if importlib.util.find_spec("hailo_platform") is not None else "onnx"
    if raw == "onnx":
        from .scrfd_onnx import ScrfdOnnx

        return ScrfdOnnx
    return Scrfd


class HailoFaceTracker:
    def __init__(self, detector_factory: Callable[[], object] = Scrfd) -> None:
        self._factory = detector_factory
        self._detector = None
        self._pool: ThreadPoolExecutor | None = None
        self._pending: Future | None = None
        self._errors = 0
        self._timeouts = 0
        self._successes = 0
        self._rebuilt = False
        self._stuck_logged = False
        self.timeout = CALL_TIMEOUT_S
        self.ok = False

    async def start(self) -> None:
        if self._detector is not None:
            return
        if self._pool is None:
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="face-track")
        loop = asyncio.get_running_loop()
        try:
            self._detector = await loop.run_in_executor(self._pool, self._factory)
            self.ok = True
        except ImportError as e:
            log.info("face tracker unavailable: %s", e)
            self.ok = False
        except Exception:
            log.exception("face tracker failed to start")
            self.ok = False

    async def stop(self) -> None:
        self.ok = False
        det, self._detector = self._detector, None
        pool, self._pool = self._pool, None
        if pool is not None:
            if det is not None and hasattr(det, "close"):
                try:
                    await asyncio.wait_for(asyncio.get_running_loop().run_in_executor(pool, det.close),
                                           CLOSE_TIMEOUT_S)
                except TimeoutError:
                    log.warning("detector close timed out; abandoning its worker")
                except Exception:
                    log.debug("detector close failed", exc_info=True)
            pool.shutdown(wait=False, cancel_futures=True)

    async def restart(self) -> None:
        """Rebuild the detector after the tracker gave up, with fresh error and timeout budgets."""
        if self._pending is not None and not self._pending.done():
            if not self._stuck_logged:
                log.warning("face detector call is still hung; not rebuilding until it returns")
                self._stuck_logged = True
            self.ok = False
            return
        self._stuck_logged = False
        await self.stop()
        self._pending = None
        self._errors = self._timeouts = self._successes = 0
        self._rebuilt = False
        await self.start()

    def _timed_out(self) -> None:
        self._timeouts += 1
        if self._timeouts >= MAX_ERRORS:
            log.warning("face detector unresponsive; marking tracker not ok")
            self.ok = False

    async def faces(self, frame) -> list[Face]:
        if not self.ok or self._detector is None or self._pool is None:
            return []
        if self._pending is not None and not self._pending.done():
            self._timed_out()
            return []
        self._pending = fut = self._pool.submit(self._detector.detect, frame)
        try:
            out = await asyncio.wait_for(asyncio.wrap_future(fut), self.timeout)
        except TimeoutError:
            self._timed_out()
            return []
        except Exception:
            log.warning("face detect failed", exc_info=True)
            await self._on_error()
            return []
        self._errors = 0
        self._timeouts = 0
        self._successes += 1
        if self._successes >= RECOVERED_AFTER:
            self._rebuilt = False
        return out

    async def run_in_worker(self, fn: Callable, *args, timeout: float | None = None):
        """Run a blocking HailoRT callable on the tracker's single worker thread."""
        if self._pool is None:
            raise RuntimeError("face tracker worker is not started")
        fut = self._pool.submit(fn, *args)
        limit = self.timeout if timeout is None else timeout
        return await asyncio.wait_for(asyncio.wrap_future(fut), limit)

    async def _on_error(self) -> None:
        self._successes = 0
        self._errors += 1
        if self._errors < MAX_ERRORS:
            return
        self._errors = 0
        if self._rebuilt:
            self.ok = False
            return
        self._rebuilt = True
        loop = asyncio.get_running_loop()
        old, self._detector = self._detector, None
        try:
            if old is not None and hasattr(old, "close"):
                await loop.run_in_executor(self._pool, old.close)
        except Exception:
            log.debug("old detector close failed", exc_info=True)
        try:
            self._detector = await loop.run_in_executor(self._pool, self._factory)
        except Exception:
            log.warning("face detector rebuild failed", exc_info=True)
            self.ok = False


async def _probe(frames: int = 10) -> int:
    from .camera import Camera

    cam = Camera()
    cam.start()
    if not cam.ok:
        print("camera: not found")
        return 1
    tracker = HailoFaceTracker()
    await tracker.start()
    if not tracker.ok:
        print("tracker: unavailable (hailo_platform or HEF missing)")
        cam.stop()
        return 1
    try:
        for i in range(frames):
            frame = None
            for _ in range(50):
                frame = cam.latest()
                if frame is not None:
                    break
                await asyncio.sleep(0.1)
            if frame is None:
                print(f"frame {i}: no frame")
                continue
            t0 = time.perf_counter()
            found = await tracker.faces(frame)
            ms = (time.perf_counter() - t0) * 1000
            print(f"frame {i}: faces={len(found)} ms={ms:.1f}")
            for f in found:
                print(f"  face width={f.box[2] - f.box[0]:.0f}px score={f.score:.2f}")
            await asyncio.sleep(0.5)
    finally:
        await tracker.stop()
        cam.stop()
    return 0


if __name__ == "__main__":
    if "--probe" in sys.argv:
        raise SystemExit(asyncio.run(_probe()))
    print("usage: python -m cabin.vision.face_track --probe")
