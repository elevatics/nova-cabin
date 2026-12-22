"""Camera tab: structured answers through the bridge, and the panel's frame refresh, state and box mapping."""
from __future__ import annotations

import asyncio
import io
import os
import threading

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PIL import Image
from PySide6.QtCore import QCoreApplication
from PySide6.QtCore import QObject
from PySide6.QtQuick import QQuickItem

from cabin.services.cabin_cam import CabinCamFeed
from test_cabin_cam import FakeCamera, FakeVlm, _bridge, _eventually, _find, _panel, _release

BOXES = [
    {"label": "driver", "confidence": 0.93, "box": [0.1, 0.2, 0.4, 0.9]},
    {"label": "bag", "confidence": 0.61, "box": [0.25, 0.25, 0.75, 0.75]},
]


class StructuredVlm(FakeVlm):
    async def ask_structured(self, frame, question_id: str, *, free_text: str | None = None) -> dict:
        self.calls.append((question_id, free_text))
        if self.gate is not None:
            import asyncio

            await asyncio.to_thread(self.gate.wait, 2.0)
        return {"summary": "Driver and a bag.", "objects": BOXES}


def _jpeg(w: int, h: int) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), (30, 140, 90)).save(buf, format="JPEG")
    return buf.getvalue()


def _feed(w: int, h: int) -> CabinCamFeed:
    jpg = _jpeg(w, h)
    return CabinCamFeed(lambda: FakeCamera(remote=True), lambda: (lambda: jpg, lambda: None), interval_s=0.01)


def test_live_scan_streams_without_overlap_and_discards_late_results():
    gate = threading.Event()

    class Streaming(StructuredVlm):
        async def ask_structured_stream(self, frame, question_id, *, free_text, on_summary):
            assert frame.shape == (48, 64, 3)
            on_summary("A bag")
            await asyncio.to_thread(gate.wait, 2)
            return {"summary": "A bag on the seat", "objects": BOXES}

    b, spawned, loop = _bridge(Streaming(), feed=_feed(64, 48))
    try:
        b.setOpen(True)
        assert _eventually(lambda: b.frameId() > 0)
        b.scan()
        assert _eventually(lambda: b.answer.get("summary") == "A bag")
        b.scan()
        assert b.busy and len(spawned) == 1
        b.setOpen(False)
        gate.set()
        assert _eventually(lambda: not b.busy)
        assert not b.answer and not b.trackedObjects()
    finally:
        gate.set()
        b.setOpen(False)
        loop.stop()


def test_scene_chip_refreshes_until_driving():
    obj, bridge, vlm, loop, keep = _panel({"camera": True}, vlm=StructuredVlm(), feed=_feed(64, 48))
    try:
        bridge.setOpen(True)
        assert _eventually(lambda: bridge.frameId() > 0)
        chip = _find(obj, "chip_scene_scan")
        chip.clicked.emit()
        assert _eventually(lambda: len(vlm.calls) >= 2 and not bridge.busy)
        assert chip.property("text") == "Stop Scan"
        assert _find(obj, "cardSummary").property("text") == "Driver and a bag."
        keep[1]._d = True
        keep[1].isDrivingChanged.emit()
        assert not obj.property("scanning") and not bridge.answer
        assert not chip.property("enabled")
    finally:
        bridge.setOpen(False)
        _release(obj, keep)
        loop.stop()


def test_structured_answer_carries_boxes_latency_and_timestamp() -> None:
    b, _, loop = _bridge(StructuredVlm())
    try:
        b.ask("rear_seat")
        assert b.busy is True and b.activeChip == "rear_seat"
        assert _eventually(lambda: b.busy is False)
        assert b.activeChip == ""
        ans = b.answer
        assert ans["summary"] == ans["text"] == "Driver and a bag."
        assert ans["objects"] == BOXES
        assert ans["latency_ms"] >= 1 and len(ans["ts"]) == 8
    finally:
        loop.stop()


def test_failed_question_has_no_boxes() -> None:
    class Boom:
        async def ask_structured(self, *a, **k):
            raise RuntimeError("daemon down")

    b, _, loop = _bridge(Boom())
    try:
        b.ask("rear_seat")
        assert _eventually(lambda: b.busy is False)
        assert b.answer["objects"] == [] and b.answer["latency_ms"] == 0
    finally:
        loop.stop()


def test_feed_reports_fps_and_age_then_resets_on_close() -> None:
    feed = _feed(64, 48)
    assert feed.stats() == (0.0, -1)
    feed.open()
    try:
        assert _eventually(lambda: feed.stats()[0] > 0)
        assert 0 <= feed.stats()[1] < 2000
    finally:
        feed.close()
    assert feed.stats() == (0.0, -1)


def test_panel_frame_url_changes_and_stops_when_muted() -> None:
    obj, bridge, _, loop, keep = _panel({"state": "empty", "camera": True}, feed=_feed(64, 48))
    try:
        bridge.setOpen(True)
        preview = _find(obj, "preview")
        seen: set[str] = set()
        assert _eventually(lambda: seen.add(preview.property("source").toString()) or len(seen) >= 3, 8.0)
        assert all(u.startswith("image://cabincam/") for u in seen)
        assert _eventually(lambda: _find(obj, "statsText").property("text").endswith(" ms"), 8.0)
        assert _find(obj, "statePillText").property("text") == "LIVE"
    finally:
        bridge.setOpen(False)
        _release(obj, keep)
        loop.stop()


def test_panel_muted_shows_pill_and_stops_polling() -> None:
    obj, bridge, _, loop, keep = _panel({"state": "empty", "camera": False}, feed=_feed(64, 48))
    try:
        assert _find(obj, "statePillText").property("text") == "MUTED"
        assert obj.findChild(QObject, "frameTimer").property("running") is False
        assert obj.findChild(QObject, "statsTimer").property("running") is False
    finally:
        _release(obj, keep)
        loop.stop()


def test_panel_busy_then_answer_updates_card_and_boxes() -> None:
    gate = threading.Event()
    obj, bridge, _, loop, keep = _panel({"state": "empty", "camera": True}, vlm=StructuredVlm(gate), feed=_feed(640, 360))
    try:
        bridge.setOpen(True)
        preview = _find(obj, "preview")
        assert _eventually(lambda: preview.property("paintedWidth") > 0, 8.0)
        bridge.ask("rear_seat")
        QCoreApplication.processEvents()
        assert _find(obj, "cardTitle").property("text") == "Looking…"
        assert _find(obj, "chip_rear_seat").property("text") == "Looking…"
        assert _find(obj, "chip_seat_items").property("enabled") is False
        assert _find(obj, "boxLayer").property("visible") is False
        gate.set()
        assert _eventually(lambda: bridge.busy is False)
        QCoreApplication.processEvents()
        assert _find(obj, "cardSummary").property("text") == "Driver and a bag."
        assert _find(obj, "cardTitle").property("text") == "Rear Seat"
        assert "ms" in _find(obj, "cardMeta").property("text")
        assert _find(obj, "boxLayer").property("visible") is True
        assert _find(obj, "box_0") is not None and _find(obj, "box_1") is not None
        assert _find(obj, "box_2") is None
        assert _find(obj, "boxChip_0").findChild(QQuickItem) is not None
    finally:
        gate.set()
        bridge.setOpen(False)
        _release(obj, keep)
        loop.stop()


def test_box_maps_to_the_painted_rect_of_a_letterboxed_frame() -> None:
    gate = threading.Event()
    gate.set()
    obj, bridge, _, loop, keep = _panel({"state": "empty", "camera": True}, vlm=StructuredVlm(gate), feed=_feed(640, 480))
    try:
        bridge.setOpen(True)
        preview = _find(obj, "preview")
        assert _eventually(lambda: preview.property("paintedWidth") > 0, 8.0)
        bridge.ask("rear_seat")
        assert _eventually(lambda: bridge.busy is False)
        QCoreApplication.processEvents()
        pw, ph = preview.property("paintedWidth"), preview.property("paintedHeight")
        fw, fh = preview.property("width"), preview.property("height")
        assert pw < fw and abs(pw / ph - 4 / 3) < 0.02            # pillarboxed 4:3 inside a 16:9 frame
        layer = _find(obj, "boxLayer")
        assert abs(layer.property("x") - (fw - pw) / 2) <= 1 and abs(layer.property("width") - pw) <= 1
        assert abs(layer.property("y") - (fh - ph) / 2) <= 1
        box = _find(obj, "box_1")                                 # [0.25, 0.25, 0.75, 0.75]
        chip = _find(obj, "boxChip_1")
        assert _find(obj, "leader_1").width() > 0
        assert 0 <= box.x() + chip.x() <= pw - chip.width() + 1
        assert 0 <= box.y() + chip.y() <= ph - chip.height() + 1
        assert abs(box.property("x") - 0.25 * pw) <= 1 and abs(box.property("y") - 0.25 * ph) <= 1
        assert abs(box.property("width") - 0.5 * pw) <= 1 and abs(box.property("height") - 0.5 * ph) <= 1
    finally:
        bridge.setOpen(False)
        _release(obj, keep)
        loop.stop()


def test_structured_failure_falls_back_to_plain_text_and_schema_rejection_is_remembered() -> None:
    import httpx

    from cabin.services import cabin_cam

    class Rejecting(FakeVlm):
        structured_calls = 0

        async def ask_structured(self, *a, **k):
            Rejecting.structured_calls += 1
            req = httpx.Request("POST", "http://x/")
            raise httpx.HTTPStatusError("bad", request=req, response=httpx.Response(422, request=req))

    cabin_cam._structured_unsupported = False
    vlm = Rejecting()
    b, _, loop = _bridge(vlm)
    try:
        for key in ("rear_seat", "seat_items"):
            b.ask(key)
            assert _eventually(lambda: b.busy is False)
            assert b.answer["objects"] == [] and b.answer["text"].startswith("answer:")
        assert Rejecting.structured_calls == 1 and len(vlm.calls) == 2
    finally:
        cabin_cam._structured_unsupported = False
        loop.stop()


def test_transient_structured_error_does_not_disable_structured() -> None:
    from cabin.services import cabin_cam

    class Flaky(StructuredVlm):
        n = 0

        async def ask_structured(self, *a, **k):
            Flaky.n += 1
            if Flaky.n == 1:
                raise RuntimeError("timeout")
            return await super().ask_structured(*a, **k)

    cabin_cam._structured_unsupported = False
    b, _, loop = _bridge(Flaky())
    try:
        for _ in range(2):
            b.ask("rear_seat")
            assert _eventually(lambda: b.busy is False)
        assert b.answer["objects"] == BOXES
    finally:
        loop.stop()


def test_empty_structured_reply_uses_plain_text() -> None:
    class Empty(FakeVlm):
        async def ask_structured(self, *a, **k):
            return {"summary": "", "objects": []}

    b, _, loop = _bridge(Empty())
    try:
        b.ask("rear_seat")
        assert _eventually(lambda: b.busy is False)
        assert b.answer["text"] == "answer:rear_occupied"
    finally:
        loop.stop()


def test_frame_id_only_changes_with_new_frames() -> None:
    feed = _feed(64, 48)
    first = feed.seq()
    assert feed.seq() == first
    feed.open()
    try:
        assert _eventually(lambda: feed.seq() > first)
    finally:
        feed.close()
    after = feed.seq()
    assert after > first and feed.seq() == after
