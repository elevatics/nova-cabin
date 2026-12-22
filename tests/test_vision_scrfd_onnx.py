import asyncio

import numpy as np
import pytest

from cabin.vision import face_track
from cabin.vision.scrfd_onnx import INPUT, STRIDES, ScrfdOnnx, anchor_centers, decode, model_path, providers


def _heads(face_at: tuple[int, int] | None, score: float = 0.9, dist: float = 4.0):
    """Synthetic SCRFD outputs: one confident anchor at stride 16 centred on ``face_at`` (input pixels)."""
    outs_s, outs_b, outs_k = [], [], []
    for s in STRIDES:
        n = (INPUT // s) ** 2 * 2
        sc = np.zeros((n, 1), np.float32)
        bb = np.zeros((n, 4), np.float32)
        kp = np.zeros((n, 10), np.float32)
        if face_at is not None and s == 16:
            cols = INPUT // s
            idx = ((face_at[1] // s) * cols + face_at[0] // s) * 2
            sc[idx] = score
            bb[idx] = dist
            kp[idx] = [-1.5, -1, 1.5, -1, 0, 0, -1, 1.5, 1, 1.5]
        outs_s.append(sc); outs_b.append(bb); outs_k.append(kp)
    return outs_s + outs_b + outs_k


def test_decode_maps_one_face_back_to_the_frame():
    # a 1280x720 frame letterboxed to 640: scale 0.5, no x pad, y pad 140
    faces = decode(_heads((320, 320)), anchor_centers(), 0.5, 0, 140, 1280, 720, conf=0.4)
    assert len(faces) == 1
    x1, y1, x2, y2 = faces[0].box
    assert (x1, y1, x2, y2) == pytest.approx((512, 232, 768, 488), abs=1)
    assert len(faces[0].kps) == 5 and all(x1 <= x <= x2 and y1 <= y <= y2 for x, y in faces[0].kps)


def test_decode_drops_low_scores_and_empty_frames():
    assert decode(_heads((320, 320), score=0.3), anchor_centers(), 0.5, 0, 140, 1280, 720, conf=0.4) == []
    assert decode(_heads(None), anchor_centers(), 0.5, 0, 140, 1280, 720, conf=0.4) == []


def test_providers_prefer_cuda_and_keep_cpu():
    assert providers(["CUDAExecutionProvider", "CPUExecutionProvider"]) == ["CUDAExecutionProvider",
                                                                          "CPUExecutionProvider"]
    assert providers(["CPUExecutionProvider"]) == ["CPUExecutionProvider"]


def test_detector_factory_choices(monkeypatch):
    import importlib.util

    assert face_track.detector_factory("onnx") is ScrfdOnnx
    assert face_track.detector_factory("hailo") is face_track.Scrfd
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "hailo_platform" else real(name, *a))
    assert face_track.detector_factory("auto") is ScrfdOnnx


def test_tracker_switched_off_reports_unavailable():
    tracker = face_track.HailoFaceTracker(face_track.detector_factory("off"))

    async def go():
        await tracker.start()
        return tracker.ok

    assert asyncio.run(go()) is False


def test_missing_model_is_an_import_error(tmp_path):
    with pytest.raises(ImportError):
        ScrfdOnnx(tmp_path / "absent.onnx")


@pytest.mark.skipif(not model_path().is_file(), reason="SCRFD-2.5G model not installed")
def test_real_model_runs_and_finds_nothing_in_a_blank_frame():
    det = ScrfdOnnx()
    assert det.detect(np.full((720, 1280, 3), 90, np.uint8)) == []
    det.close()


def test_shared_model_store_and_explicit_overrides(tmp_path, monkeypatch):
    monkeypatch.delenv("FACE_MODEL", raising=False)
    monkeypatch.delenv("NOVA_MODEL_HOME", raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("NOVA_HOME", str(tmp_path))
    shared = tmp_path / "models" / "scrfd_2.5g_kps.onnx"
    shared.parent.mkdir()
    shared.touch()
    assert model_path() == shared
    monkeypatch.setenv("NOVA_MODEL_HOME", str(tmp_path / "custom"))
    assert model_path() == tmp_path / "custom" / shared.name
    monkeypatch.setenv("FACE_MODEL", str(tmp_path / "explicit.onnx"))
    assert model_path() == tmp_path / "explicit.onnx"
