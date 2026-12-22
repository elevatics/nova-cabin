"""Short-lived, in-memory motion updates for normalized scene-answer boxes."""
from __future__ import annotations

from time import monotonic

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None


def _gray(jpeg: bytes):
    if not jpeg:
        return None
    frame = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
    if frame is not None and max(frame.shape) > 384:
        scale = 384 / max(frame.shape)
        frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return frame


def _move(previous, current, obj: dict, *, seeding: bool) -> dict | None:
    h, w = current.shape
    left, top, right, bottom = obj["box"]
    x0, x1 = round(left * w), round(right * w)
    y0, y1 = round(top * h), round(bottom * h)
    if x1 - x0 < 5 or y1 - y0 < 5:
        return None

    # Include a thin outline so even a solid object can be matched by its edges.
    x0, x1 = max(0, x0 - 2), min(w, x1 + 2)
    y0, y1 = max(0, y0 - 2), min(h, y1 + 2)
    patch = previous[y0:y1, x0:x1]
    if cv2.meanStdDev(patch)[1].item() < 8:
        return None

    # Inference may be many frames behind. Only search locally once caught up.
    radius = max(w, h) if seeding else max(w, h) // 8
    sx, sy = max(0, x0 - radius), max(0, y0 - radius)
    search = current[sy:y1 + radius, sx:x1 + radius]
    scores = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(scores)
    if score < (0.72 if seeding else 0.65):
        return None

    # Reject competing locations, ignoring neighboring pixels of the same peak.
    rx, ry = (x1 - x0) // 3, (y1 - y0) // 3
    scores[max(0, y - ry):y + ry + 1, max(0, x - rx):x + rx + 1] = -1
    if cv2.minMaxLoc(scores)[1] > score - 0.05:
        return None
    dx, dy = (sx + x - x0) / w, (sy + y - y0) / h
    return {**obj, "box": [max(0.0, left + dx), max(0.0, top + dy),
                           min(1.0, right + dx), min(1.0, bottom + dy)]}


class SceneTracker:
    """Advance boxes on one preview worker; a fresh seed replaces all tracks."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._frame = None
        self._objects: list[dict] = []
        self._seeded_at = self._last_frame_at = 0.0

    def update(self, jpeg: bytes, seed: tuple[bytes, list[dict]] | None = None) -> list[dict]:
        if cv2 is None:
            return []
        now = monotonic()
        if seed is not None:
            self.reset()
            self._seeded_at = now
            self._objects = seed[1]
        elif now - self._seeded_at >= 3 or now - self._last_frame_at >= 0.75:
            self.reset()
        if not self._objects:
            return []

        try:
            previous = _gray(seed[0]) if seed is not None else self._frame
            current = _gray(jpeg)
            if previous is None or current is None or previous.shape != current.shape:
                self.reset()
                return []
            self._objects = [
                moved for obj in self._objects
                if (moved := _move(previous, current, obj, seeding=seed is not None)) is not None
            ]
        except cv2.error:
            self.reset()
            return []
        self._last_frame_at = now
        self._frame = current if self._objects else None
        return [{**obj, "box": obj["box"].copy()} for obj in self._objects]


class ItemTrail:
    """Only retain coarse view zones for unambiguous personal items, never pixels."""
    items = {"phone", "wallet", "keys", "glasses", "bag", "backpack", "bottle", "laptop", "umbrella", "book"}

    def __init__(self):
        self.reset()

    def reset(self):
        self.entries = {}
        self.pending = {}

    def update(self, boxes, now):
        visible = {}
        for box in boxes:
            words = str(box.get("label", "")).lower().split()
            item = next((w for w in words if w in self.items), None)
            if not item or box.get("confidence", 0) < .65:
                continue
            x, _, right, _ = box["box"]
            center = (x + right) / 2
            zone = "left" if center < .32 else "right" if center > .68 else "center"
            visible[item] = None if item in visible else zone
        self.pending = {k: v for k, v in self.pending.items() if visible.get(k) == v[0]}
        for item, zone in visible.items():
            if not zone:
                continue
            _, since = self.pending.setdefault(item, (zone, now))
            if now - since < .35:
                continue
            old = self.entries.get(item)
            previous = old[0] if old and old[0] != zone else old[1] if old else ""
            self.entries[item] = (zone, previous, now)
        self.entries = {k: v for k, v in self.entries.items() if now - v[2] <= 30}

    def summary(self, now):
        rows = []
        for item, (zone, previous, seen) in sorted(self.entries.items(), key=lambda row: -row[1][2]):
            age = now - seen
            if age <= 30:
                location = f"{previous} → {zone}" if previous else zone
                suffix = f" · last seen {int(age)}s ago" if age >= 1 else ""
                rows.append(f"{item.title()}  {location}{suffix}")
        return rows[:2]


class PreviewFaces:
    """Anonymous preview geometry only. Never used for presence or authorization."""

    def __init__(self):
        self.face = self.eye = None
        self.disabled = cv2 is None

    def detect(self, jpeg):
        if self.disabled:
            return []
        try:
            if self.face is None:
                base = cv2.data.haarcascades
                self.face = cv2.CascadeClassifier(base + "haarcascade_frontalface_default.xml")
                self.eye = cv2.CascadeClassifier(base + "haarcascade_eye.xml")
            gray = _gray(jpeg)
            if gray is None:
                return []
            h, w = gray.shape
            boxes = []
            for x, y, a, b in self.face.detectMultiScale(gray, 1.15, 6, minSize=(36, 36)):
                x, y, a, b = map(int, (x, y, a, b))
                upper = gray[y:y + b * 2 // 3, x:x + a]
                eyes = self.eye.detectMultiScale(upper, 1.12, 5, minSize=(8, 8))
                points = sorted(((u + i / 2, v + j / 2) for u, v, i, j in eyes))
                pair = []
                if len(points) == 2 and points[1][0] - points[0][0] > a / 4 and abs(points[0][1] - points[1][1]) < b / 5:
                    pair = [[float(u / a), float(v / b)] for u, v in points]
                boxes.append({"label": "Face", "box": [x/w, y/h, (x+a)/w, (y+b)/h], "eyes": pair})
            return boxes
        except (AttributeError, cv2.error):
            self.disabled = True
            return []
