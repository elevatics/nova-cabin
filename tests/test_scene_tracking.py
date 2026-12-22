"""Synthetic JPEG previews for scene box motion."""
import pytest

from cabin.vision import scene_tracking

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")


def _preview(*positions):
    frame = np.zeros((120, 200), dtype=np.uint8)
    for x, y in positions:
        frame[y:y + 24, x:x + 40] = 215
        frame[y + 4:y + 18, x + 5:x + 12] = 30
    return cv2.imencode(".jpg", frame)[1].tobytes()


def _seed():
    return _preview((20, 24)), [{"label": "bag", "confidence": 0.8, "box": [0.1, 0.2, 0.3, 0.4]}]


def test_delayed_seed_then_incremental_motion():
    tracker = scene_tracking.SceneTracker()
    seed = _seed()
    moved, = tracker.update(_preview((100, 48)), seed)
    assert moved == {**seed[1][0], "box": pytest.approx([0.5, 0.4, 0.7, 0.6])}
    assert seed[1][0]["box"] == [0.1, 0.2, 0.3, 0.4]
    for x in (110, 120, 130, 140):
        moved, = tracker.update(_preview((x, 60)))
        assert moved["box"] == pytest.approx([x / 200, 0.5, (x + 40) / 200, 0.7])


def test_no_match_or_ambiguous_seed():
    tracker = scene_tracking.SceneTracker()
    assert tracker.update(_preview(), _seed()) == []
    assert tracker.update(_preview((20, 24), (100, 24)), _seed()) == []
    assert tracker.update(_preview(), (_preview(), _seed()[1])) == []


def test_lost_tracks_do_not_reappear():
    tracker = scene_tracking.SceneTracker()
    jpeg, objects = _seed()
    for missing in (_preview(), b"broken", b""):
        assert tracker.update(jpeg, (jpeg, objects))
        assert tracker.update(missing) == []
        assert tracker.update(jpeg) == []
    assert tracker.update(jpeg, (jpeg, objects))
    assert tracker.update(jpeg, (jpeg, [])) == []
    assert tracker.update(jpeg, (jpeg, objects))
    tracker.reset()
    assert tracker.update(jpeg) == []


def test_tracks_expire_even_with_good_matches(monkeypatch):
    tracker = scene_tracking.SceneTracker()
    now = 0.0
    monkeypatch.setattr(scene_tracking, "monotonic", lambda: now)
    jpeg, objects = _seed()
    assert tracker.update(jpeg, (jpeg, objects))
    for now in (0.5, 1, 1.5, 2, 2.5):
        assert tracker.update(jpeg)
    now = 3
    assert tracker.update(jpeg) == []
    assert tracker.update(jpeg, (jpeg, objects))
    now = 4
    assert tracker.update(jpeg) == []


def test_optional_opencv(monkeypatch):
    monkeypatch.setattr(scene_tracking, "cv2", None)
    assert scene_tracking.SceneTracker().update(b"frame", _seed()) == []


def test_trail_requires_consistency_and_expires():
    from cabin.vision.scene_tracking import ItemTrail
    t = ItemTrail()
    a = dict(label="phone", confidence=.9, box=[.1,.1,.2,.2])
    b = dict(a, box=[.8,.1,.9,.2])
    t.update([a], 0)
    assert not t.summary(.1)
    t.update([a], .5)
    t.update([b], 1)
    t.update([b], 1.5)
    assert "left → right" in t.summary(1.5)[0]
    assert not t.summary(35)


def test_preview_eye_points_move_with_face():
    detector = scene_tracking.PreviewFaces()
    assert detector.detect(_preview()) == []
    assert not detector.disabled

    class Boxes:
        def __init__(self, *boxes):
            self.boxes = boxes

        def detectMultiScale(self, *args, **kwargs):
            return self.boxes

    detector.eye = Boxes((10, 15, 10, 10), (40, 15, 10, 10))
    for x in (20, 22):
        detector.face = Boxes((x, 10, 60, 60))
        face, = detector.detect(_preview())
        assert face["box"][0] == x / 200
        assert face["eyes"] == [[0.25, 1 / 3], [0.75, 1 / 3]]
