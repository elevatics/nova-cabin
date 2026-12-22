"""SCRFD-2.5G face detection on ONNX Runtime: CUDA when available, else CPU.

The same ``detect(rgb) -> list[Face]`` contract as the Hailo ``Scrfd``, so ``HailoFaceTracker`` runs either one.
The model is InsightFace's ``det_2.5g`` (buffalo_m), 640x640, five landmarks per face.
"""
from __future__ import annotations

import logging
import os
import threading
from pathlib import Path

import numpy as np

from cabin.config import models_dir

from .scrfd import Face, _letterbox, _nms, plausible_face, widen_box

log = logging.getLogger("vision.scrfd_onnx")

MODEL_FILE = "scrfd_2.5g_kps.onnx"
INPUT = 640
STRIDES = (8, 16, 32)
ANCHORS = 2
DEFAULT_MIN_SCORE = 0.4


def model_path() -> Path:
    """``FACE_MODEL``, else ``<models_dir>/scrfd_2.5g_kps.onnx``."""
    raw = os.environ.get("FACE_MODEL", "").strip()
    if raw:
        return Path(raw).expanduser()
    default = models_dir() / MODEL_FILE
    shared = Path(os.environ.get("NOVA_HOME") or "~/.nova").expanduser() / "models" / MODEL_FILE
    if not os.environ.get("NOVA_MODEL_HOME") and not default.is_file() and shared.is_file():
        return shared
    return default


def min_score() -> float:
    try:
        return float(os.environ.get("FACE_ONNX_MIN_SCORE", DEFAULT_MIN_SCORE))
    except ValueError:
        return DEFAULT_MIN_SCORE


def providers(available: list[str]) -> list[str]:
    """CUDA first when the installed ONNX Runtime has it; CPU always last."""
    return [p for p in ("CUDAExecutionProvider",) if p in available] + ["CPUExecutionProvider"]


def anchor_centers(size: int = INPUT) -> dict[int, np.ndarray]:
    out = {}
    for s in STRIDES:
        n = size // s
        grid = np.stack(np.mgrid[:n, :n][::-1], axis=-1).reshape(-1, 2).astype(np.float32) * s
        out[s] = np.repeat(grid, ANCHORS, axis=0)
    return out


def decode(outputs: list[np.ndarray], centers: dict[int, np.ndarray], scale: float, px: int, py: int,
           img_w: int, img_h: int, conf: float) -> list[Face]:
    """SCRFD heads in ONNX order: three score maps, three box maps, three landmark maps (strides 8, 16, 32)."""
    boxes, scores, kpss = [], [], []
    for i, s in enumerate(STRIDES):
        sc = outputs[i].reshape(-1)
        keep = np.where(sc >= conf)[0]
        if keep.size == 0:
            continue
        c = centers[s][keep]
        d = outputs[i + 3].reshape(-1, 4)[keep] * s
        k = outputs[i + 6].reshape(-1, 10)[keep] * s
        boxes.append(np.stack([c[:, 0] - d[:, 0], c[:, 1] - d[:, 1], c[:, 0] + d[:, 2], c[:, 1] + d[:, 3]], 1))
        kpss.append(k.reshape(-1, 5, 2) + c[:, None, :])
        scores.append(sc[keep])
    if not boxes:
        return []
    b, sc, k = np.concatenate(boxes), np.concatenate(scores), np.concatenate(kpss)
    faces: list[Face] = []
    for i in _nms(b, sc):
        bx = ((b[i, [0, 2]] - px) / scale).clip(0, img_w - 1)
        by = ((b[i, [1, 3]] - py) / scale).clip(0, img_h - 1)
        pts = [(float(np.clip((x - px) / scale, 0, img_w - 1)), float(np.clip((y - py) / scale, 0, img_h - 1)))
               for x, y in k[i]]
        box = widen_box((float(bx[0]), float(by[0]), float(bx[1]), float(by[1])), pts, img_w, img_h)
        face = Face(box, float(sc[i]), pts)
        if plausible_face(face, img_w, img_h, score=conf):
            faces.append(face)
    faces.sort(key=lambda f: -f.score)
    return faces


class ScrfdOnnx:
    """Blocking detector; call it from one thread only. Raises ``ImportError`` when it cannot run here."""

    def __init__(self, path: str | Path | None = None, conf: float | None = None) -> None:
        try:
            import onnxruntime as ort
        except ImportError as e:
            raise ImportError(f"onnxruntime is not installed ({e})") from e
        model = Path(path) if path else model_path()
        if not model.is_file():
            raise ImportError(f"face model not found at {model}")
        preload = getattr(ort, "preload_dlls", None)
        if preload is not None:
            try:
                preload()
            except Exception:
                log.debug("onnxruntime preload_dlls failed", exc_info=True)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        for pool in ("intra_op", "inter_op"):
            options.add_session_config_entry(f"session.{pool}.allow_spinning", "0")
        self._sess = ort.InferenceSession(str(model), sess_options=options, providers=providers(ort.get_available_providers()))
        self._input = self._sess.get_inputs()[0].name
        self._conf = min_score() if conf is None else conf
        self._centers = anchor_centers()
        self._closed = threading.Event()
        self.provider = self._sess.get_providers()[0]
        log.info("face detector scrfd-2.5g on %s (min score %.2f)", self.provider, self._conf)

    def detect(self, rgb: np.ndarray) -> list[Face]:
        h, w = rgb.shape[:2]
        canvas, scale, px, py = _letterbox(rgb, (INPUT, INPUT))
        x = ((canvas.astype(np.float32) - 127.5) / 128.0).transpose(2, 0, 1)[None]
        outputs = self._sess.run(None, {self._input: np.ascontiguousarray(x)})
        return decode(outputs, self._centers, scale, px, py, w, h, self._conf)

    def close(self) -> None:
        if self._closed.is_set():
            return
        self._closed.set()
        self._sess = None
