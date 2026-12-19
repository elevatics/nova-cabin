"""Driver monitoring heuristics, Hailo YOLOv8m/pose decoding, and debounced DMS loop.

Heuristics are adapted from Hailo's SCRFD/pose utilities (MIT License, Copyright (c) 2024 Hailo)
and exclude all emotion or stress inference.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
import threading
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np

from . import hailo_models
from .scrfd import Face, _letterbox, _nms

log = logging.getLogger("vision.dms")

INFER_TIMEOUT_MS = 5000
MIN_FACE_SCORE = 0.6
MIN_FACE_FRAC = 0.04
MAX_FACE_FRAC = 0.85
MIN_ASPECT, MAX_ASPECT = 0.45, 1.9
MIN_EYE_CONF = 0.5
YAW_LIMIT_DEG = 25.0
OCCLUSION_FRAC = 0.10

OCCLUDERS = frozenset({
    "book", "cell phone", "laptop", "remote", "bottle", "cup", "wine glass", "bowl", "mouse",
    "keyboard", "scissors", "toothbrush", "umbrella", "handbag", "teddy bear", "frisbee",
})

COCO_NAMES = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle",
    "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",
    "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book",
    "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush",
)


def _unletterbox(xs: np.ndarray, ys: np.ndarray, scale: float, px: int, py: int,
                 w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    return (np.clip((xs - px) / scale, 0, max(w - 1, 0)),
            np.clip((ys - py) / scale, 0, max(h - 1, 0)))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


def _softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e / np.sum(e, axis=-1, keepdims=True)


def parse_nms_by_class(per_class: list, in_hw: tuple[int, int], scale: float, px: int, py: int,
                       img_w: int, img_h: int, conf: float = 0.35) -> list[dict]:
    """Decode Hailo on-chip-NMS YOLOv8 detections into ``{class, confidence, bbox}`` dicts."""
    th, tw = in_hw
    dets: list[dict] = []
    for cls, arr in enumerate(per_class):
        arr = np.asarray(arr)
        if arr.size == 0:
            continue
        for ymin, xmin, ymax, xmax, score in arr.reshape(-1, 5):
            if score < conf:
                continue
            xs, ys = _unletterbox(np.array([xmin * tw, xmax * tw]), np.array([ymin * th, ymax * th]),
                                  scale, px, py, img_w, img_h)
            dets.append({
                "class": COCO_NAMES[cls] if cls < len(COCO_NAMES) else str(cls),
                "confidence": round(float(score), 4),
                "bbox": [round(float(xs[0]), 1), round(float(ys[0]), 1),
                         round(float(xs[1]), 1), round(float(ys[1]), 1)],
            })
    dets.sort(key=lambda d: -d["confidence"])
    return dets


def _decode_pose_branch(box: np.ndarray, score: np.ndarray, kpts: np.ndarray, stride: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    h, w = box.shape[:2]
    gx, gy = np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)
    centers = np.stack((gx.ravel() * stride, gy.ravel() * stride), axis=1)
    distributions = box.reshape(1, h * w, 4, 16)
    distances = np.sum(_softmax(distributions) * np.arange(16), axis=-1) * stride
    decoded = np.empty((h * w, 4), dtype=np.float32)
    decoded[:, 0] = centers[:, 0] - distances[0, :, 0]
    decoded[:, 1] = centers[:, 1] - distances[0, :, 1]
    decoded[:, 2] = centers[:, 0] + distances[0, :, 2]
    decoded[:, 3] = centers[:, 1] + distances[0, :, 3]
    points = kpts.reshape(h * w, 17, 3).copy()
    points[..., :2] *= 2.0
    points[..., :2] = stride * (points[..., :2] - 0.5) + centers[:, None, :]
    return decoded, score.reshape(h * w), points


def parse_pose(raw: dict[str, np.ndarray], in_hw: tuple[int, int], scale: float, px: int, py: int,
               img_w: int, img_h: int, conf: float = 0.35) -> list[dict]:
    """Decode Hailo YOLOv8m-pose tensors into ``{class, confidence, bbox, keypoints}`` dicts."""
    branches: list[tuple[np.ndarray, int, int]] = []
    for value in raw.values():
        tensor = value[0] if value.ndim == 4 and value.shape[0] == 1 else value
        if tensor.ndim != 3:
            raise ValueError(f"unexpected pose output shape {value.shape}")
        branches.append((tensor, tensor.shape[0], tensor.shape[2]))

    decoded_boxes, decoded_scores, decoded_kpts = [], [], []
    for grid_h in sorted({b[1] for b in branches}, reverse=True):
        group = [b for b in branches if b[1] == grid_h]
        box = next(b[0] for b in group if b[2] == 64)
        score = next(b[0] for b in group if b[2] == 1)
        kpts = next(b[0] for b in group if b[2] == 51)
        boxes, scores, points = _decode_pose_branch(box, score, kpts, in_hw[0] // grid_h)
        decoded_boxes.append(boxes)
        decoded_scores.append(scores)
        decoded_kpts.append(points)

    boxes = np.concatenate(decoded_boxes)
    scores = np.concatenate(decoded_scores)
    points = np.concatenate(decoded_kpts)
    sel = np.flatnonzero(scores >= conf)
    if not sel.size:
        return []
    boxes, scores, points = boxes[sel], scores[sel], points[sel]
    keep = _nms(boxes, scores, 0.7)[:100]
    detections: list[dict] = []
    for i in keep:
        xs, ys = _unletterbox(boxes[i, [0, 2]], boxes[i, [1, 3]], scale, px, py, img_w, img_h)
        kx, ky = _unletterbox(points[i, :, 0], points[i, :, 1], scale, px, py, img_w, img_h)
        joint_scores = _sigmoid(points[i, :, 2])
        detections.append({
            "class": "person",
            "confidence": round(float(scores[i]), 4),
            "bbox": [round(float(xs[0]), 1), round(float(ys[0]), 1),
                     round(float(xs[1]), 1), round(float(ys[1]), 1)],
            "keypoints": [[round(float(x), 1), round(float(y), 1), round(float(s), 4)]
                          for x, y, s in zip(kx, ky, joint_scores)],
        })
    detections.sort(key=lambda d: -d["confidence"])
    return detections


class _SharedHailoModel:
    """Base runner for a CV HEF executed on a single worker thread."""

    def __init__(self, hef_name: str, hef: str | Path | None = None, conf: float = 0.35) -> None:
        from hailo_platform import FormatType, VDevice

        path = str(hef or hailo_models.hef(hef_name))
        params = VDevice.create_params()
        params.group_id = "SHARED"
        self._conf = conf
        self._vdevice = VDevice(params)
        self._model = self._vdevice.create_infer_model(path)
        self._model.input().set_format_type(FormatType.UINT8)
        for out in self._model.outputs:
            out.set_format_type(FormatType.FLOAT32)
        self._ctx = self._model.configure()
        self._configured = self._ctx.__enter__()
        self._in_hw = tuple(self._model.input().shape)[:2]
        self._names = [o.name for o in self._model.outputs]
        self._closed = threading.Event()

    def _infer(self, rgb: np.ndarray) -> tuple[dict[str, np.ndarray], float, int, int, int, int]:
        h, w = rgb.shape[:2]
        canvas, scale, px, py = _letterbox(rgb, self._in_hw)
        bindings = self._configured.create_bindings()
        bindings.input().set_buffer(np.ascontiguousarray(canvas, dtype=np.uint8))
        for out in self._model.outputs:
            bindings.output(out.name).set_buffer(np.empty(out.shape, dtype=np.float32))
        self._configured.wait_for_async_ready(timeout_ms=INFER_TIMEOUT_MS)
        self._configured.run_async([bindings]).wait(INFER_TIMEOUT_MS)
        raw = {n: bindings.output(n).get_buffer() for n in self._names}
        return raw, scale, px, py, w, h

    def close(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        try:
            self._ctx.__exit__(None, None, None)
        finally:
            self._configured = None
            self._vdevice = None


class YoloDetect(_SharedHailoModel):
    def __init__(self, hef: str | Path | None = None, conf: float = 0.35) -> None:
        super().__init__("yolov8m.hef", hef=hef, conf=conf)

    def detect(self, rgb: np.ndarray) -> list[dict]:
        raw, scale, px, py, w, h = self._infer(rgb)
        per_class = next(iter(raw.values()))
        return parse_nms_by_class(per_class, self._in_hw, scale, px, py, w, h, self._conf)


class YoloPose(_SharedHailoModel):
    def __init__(self, hef: str | Path | None = None, conf: float = 0.35) -> None:
        super().__init__("yolov8m_pose.hef", hef=hef, conf=conf)

    def detect(self, rgb: np.ndarray) -> list[dict]:
        raw, scale, px, py, w, h = self._infer(rgb)
        return parse_pose(raw, self._in_hw, scale, px, py, w, h, self._conf)


class HailoDmsModels:
    """Lazy YOLOv8m + YOLOv8m-pose pair executed on the tracker's single worker thread."""

    def __init__(self) -> None:
        self._det = None
        self._pose = None
        self._det_tried = False
        self._pose_tried = False

    def detect(self, rgb: np.ndarray) -> tuple[list[dict], list[dict]]:
        if not self._det_tried:
            self._det_tried = True
            try:
                self._det = YoloDetect()
            except (ImportError, FileNotFoundError, OSError, RuntimeError) as exc:
                log.info("dms object detector unavailable: %s", exc)
        if not self._pose_tried:
            self._pose_tried = True
            try:
                self._pose = YoloPose()
            except (ImportError, FileNotFoundError, OSError, RuntimeError) as exc:
                log.info("dms pose detector unavailable: %s", exc)
        objects = self._det.detect(rgb) if self._det is not None else []
        poses = self._pose.detect(rgb) if self._pose is not None else []
        return objects, poses

    def close(self) -> None:
        for attr in ("_det", "_pose"):
            model = getattr(self, attr)
            setattr(self, attr, None)
            if model is not None:
                try:
                    model.close()
                except Exception:
                    log.debug("dms model close failed", exc_info=True)


def _as_face_dict(face: Face | dict) -> dict:
    if isinstance(face, Face):
        return {"confidence": float(face.score), "bbox": list(face.box), "landmarks": [list(p) for p in face.kps]}
    return {
        "confidence": float(face.get("confidence", face.get("score", 0.0))),
        "bbox": list(face.get("bbox", face.get("box", (0.0, 0.0, 0.0, 0.0)))),
        "landmarks": [list(p) for p in face.get("landmarks", face.get("kps", ()))],
    }


def _plausible_face(face: dict, img_w: int) -> bool:
    x1, y1, x2, y2 = face["bbox"]
    w, h = x2 - x1, y2 - y1
    if face["confidence"] < MIN_FACE_SCORE or w <= 0 or h <= 0 or img_w <= 0:
        return False
    if not MIN_FACE_FRAC <= w / img_w <= MAX_FACE_FRAC:
        return False
    return MIN_ASPECT <= w / h <= MAX_ASPECT


def _select_driver(faces: list[Face | dict], img_w: int, img_h: int) -> dict | None:
    norm = [_as_face_dict(f) for f in faces]
    good = [f for f in norm if _plausible_face(f, img_w)]
    if not good:
        return None
    area_den = max(img_w * max(img_h, 1), 1)
    half_w = max(img_w / 2, 1.0)

    def rank(f: dict) -> float:
        x1, y1, x2, y2 = f["bbox"]
        area = (x2 - x1) * (y2 - y1) / area_den
        off = abs((x1 + x2) / 2 - img_w / 2) / half_w
        return area * (1.0 - 0.5 * min(off, 1.0))

    return max(good, key=rank)


def head_yaw_deg(face: dict | None) -> float | None:
    if not face or len(face.get("landmarks", ())) < 3:
        return None
    pts = np.asarray(face["landmarks"], dtype=np.float32)
    eye_mid = (pts[0] + pts[1]) / 2
    eye_distance = max(float(np.linalg.norm(pts[0] - pts[1])), 1.0)
    return float(np.degrees(np.arctan2(pts[2, 0] - eye_mid[0], eye_distance)))


def head_yaw_bucket(yaw_deg: float | None) -> str:
    if yaw_deg is None:
        return "center"
    if yaw_deg <= -YAW_LIMIT_DEG:
        return "left"
    if yaw_deg >= YAW_LIMIT_DEG:
        return "right"
    return "center"


def phone_in_hand(objects: list[dict], poses: list[dict], img_w: int) -> bool:
    phones = [d for d in objects if d.get("class") == "cell phone"]
    if not phones:
        return False
    wrists = []
    for pose in poses:
        kps = pose.get("keypoints", ())
        for index in (9, 10):
            if index < len(kps) and kps[index][2] >= 0.3:
                wrists.append(np.array(kps[index][:2], dtype=np.float32))
    for phone in phones:
        x1, y1, x2, y2 = phone["bbox"]
        center = np.array([(x1 + x2) / 2, (y1 + y2) / 2], dtype=np.float32)
        if any(np.linalg.norm(center - wrist) <= 0.15 * img_w for wrist in wrists):
            return True
    return False


def face_occluded(face: dict, objects: list[dict], poses: list[dict]) -> bool:
    x1, y1, x2, y2 = face["bbox"]
    w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    area = w * h
    for o in objects:
        if o.get("class") not in OCCLUDERS:
            continue
        ox1, oy1, ox2, oy2 = o["bbox"]
        inter = max(0.0, min(x2, ox2) - max(x1, ox1)) * max(0.0, min(y2, oy2) - max(y1, oy1))
        if inter / area >= OCCLUSION_FRAC:
            return True
    for pose in poses:
        kps = pose.get("keypoints", ())
        for index in (9, 10):
            if index >= len(kps):
                continue
            wx, wy, ws = kps[index]
            if ws >= 0.3 and x1 - w <= wx <= x2 + w and y1 - 0.3 * h <= wy <= y2 + 0.1 * h:
                return True
    return False


def eyes_visible(face: dict, poses: list[dict], objects: list[dict] | None = None) -> bool:
    if face["confidence"] < MIN_FACE_SCORE:
        return False
    if face_occluded(face, objects or [], poses):
        return False
    x1, y1, x2, y2 = face["bbox"]
    owner = None
    for pose in poses:
        kps = pose.get("keypoints", ())
        if len(kps) < 3:
            continue
        nose, left_eye = kps[0], kps[1]
        if (x1 <= nose[0] <= x2 and y1 <= nose[1] <= y2) or (
                x1 <= left_eye[0] <= x2 and y1 <= left_eye[1] <= y2):
            owner = pose
            break
    if owner is None:
        return True
    kps = owner["keypoints"]
    return kps[1][2] >= MIN_EYE_CONF and kps[2][2] >= MIN_EYE_CONF


def assess(faces: list[Face | dict], objects: list[dict], poses: list[dict], w: int, h: int) -> dict:
    """Assess driver attention state from detections without emotion or stress fields."""
    face = _select_driver(faces, w, h)
    yaw = head_yaw_deg(face)
    bucket = head_yaw_bucket(yaw)
    phone = phone_in_hand(objects, poses, w)
    visible = bool(face and eyes_visible(face, poses, objects))
    on_road = bool(visible and yaw is not None and abs(yaw) < YAW_LIMIT_DEG)
    return {
        "eyes_on_road": on_road,
        "phone_in_hand": phone,
        "head_yaw_bucket": bucket,
    }


class DmsLoop:
    """Debounced (``>= 3 s``) DMS publisher emitting ``dms.state`` on sustained changes."""

    def __init__(self, camera, tracker, bus, *, hz: float = 1.0, debounce_s: float = 3.0,
                 detector=None, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], object] = asyncio.sleep) -> None:
        self._camera = camera
        self._tracker = tracker
        self._bus = bus
        self._hz = max(float(hz), 0.1)
        self._debounce_s = max(float(debounce_s), 0.0)
        self._detector = detector
        self._clock = clock
        self._sleep = sleep
        self._published: dict | None = None
        self._candidate: dict | None = None
        self._candidate_since = 0.0
        self._stop = False

    @property
    def state(self) -> dict | None:
        return dict(self._published) if self._published is not None else None

    def stop(self) -> None:
        self._stop = True

    async def _objects_and_poses(self, frame: np.ndarray) -> tuple[list[dict], list[dict]]:
        det = self._detector
        if det is None:
            return [], []
        try:
            if isinstance(det, HailoDmsModels) and self._tracker is not None and self._tracker.ok:
                return await self._tracker.run_in_worker(det.detect, frame)
            res = det(frame) if callable(det) else det.detect(frame)
            if inspect.isawaitable(res):
                res = await res
            return res
        except Exception:
            log.debug("dms secondary models skipped", exc_info=True)
            return [], []

    async def step(self) -> dict | None:
        if self._camera is None or not getattr(self._camera, "ok", False):
            return None
        frame = await asyncio.to_thread(self._camera.latest)
        if frame is None:
            return None
        h, w = frame.shape[:2]
        faces = (await self._tracker.faces(frame)) if (self._tracker is not None and self._tracker.ok) else []
        objects, poses = await self._objects_and_poses(frame)
        cur = assess(faces, objects, poses, w, h)
        now = self._clock()
        if cur == self._published:
            self._candidate = None
            return None
        if cur != self._candidate:
            self._candidate = cur
            self._candidate_since = now
        if now - self._candidate_since < self._debounce_s:
            return None
        self._published = dict(cur)
        self._candidate = None
        if self._bus is not None:
            self._bus.publish("dms.state", dict(cur))
        return dict(cur)

    async def run(self) -> None:
        try:
            while not self._stop:
                await self.step()
                await self._sleep(1.0 / self._hz)
        finally:
            if isinstance(self._detector, HailoDmsModels):
                if self._tracker is not None and getattr(self._tracker, "_pool", None) is not None:
                    try:
                        await self._tracker.run_in_worker(self._detector.close, timeout=2.0)
                    except (RuntimeError, TimeoutError, OSError):
                        self._detector.close()
                else:
                    self._detector.close()
