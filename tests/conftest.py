import os
import tempfile

os.environ["NOVA_AUDIO_MUTE"] = "1"
# A developer .env must not change VAD behaviour under test.
for _k, _v in (("VAD_ENGINE", "energy"), ("VAD_ENHANCE", "off"), ("DRIVER_GATE", "off"), ("AEC", "off")):
    os.environ[_k] = _v
# Tests never touch the real wallet, ledger, memory or last-fix files.
os.environ["NOVA_CABIN_DATA"] = tempfile.mkdtemp(prefix="nova-cabin-tests-")

import pytest  # noqa: E402

_HOOKS = ("vocabulary_provider", "on_asr_retry", "on_asr_ok", "gate_bypass", "wake_required", "wake_transcriber")


class _SilentMic:
    """The engine's microphone in tests: present, but it never captures, so a real mic on the test host
    (the Pi's XVF3800) cannot start turns. Tests of ``cabin.audio.Microphone`` itself are unaffected."""

    available = True

    def __init__(self, on_frame=None, device=None, channel=None) -> None:
        self.on_frame = on_frame

    def close(self) -> None:
        pass


@pytest.fixture(autouse=True)
def _no_real_microphone(monkeypatch):
    monkeypatch.setattr("cabin.engine.Microphone", _SilentMic)


@pytest.fixture(autouse=True)
def _no_real_camera(monkeypatch):
    """No test opens the host's webcam or the Hailo, whatever settings it builds: the camera finds no device and
    the detector cannot be constructed. A test that needs either injects a fake (``Camera._source``, the tracker's
    ``detector_factory``)."""
    monkeypatch.setenv("VISION", "off")
    from cabin.vision import camera, dms, scrfd, vlm

    def no_device(self):
        return None

    def no_detector(self, *args, **kwargs):
        raise ImportError("the Hailo detector is disabled in tests")

    def no_vlm(self, *args, **kwargs):
        raise ImportError("the Hailo VLM worker is disabled in tests")

    monkeypatch.setattr(camera.Camera, "_source", no_device)
    monkeypatch.setattr(scrfd.Scrfd, "__init__", no_detector)
    monkeypatch.setattr(dms.YoloDetect, "__init__", no_detector)
    monkeypatch.setattr(dms.YoloPose, "__init__", no_detector)
    monkeypatch.setattr(vlm.HailoVlm, "_spawn_process", no_vlm)


@pytest.fixture(autouse=True)
def _restore_frontend_hooks():
    """The frontend plugin swaps module-level hooks; put the defaults back after every test."""
    from cabin import frontend
    saved = {name: getattr(frontend, name) for name in _HOOKS}
    yield
    for name, fn in saved.items():
        setattr(frontend, name, fn)


def pytest_configure(config):
    config.addinivalue_line("markers", "needs_increment(n): needs a behaviour of the Pipecat LLM pipeline that "
                                       "increment n of the plan adds; runs on the engine loop only until then")


@pytest.fixture(params=["engine", "pipecat"])
def brain(request):
    """Turn-loop rig factory for the characterization tests: the engine loop and ``LLM_PIPELINE=pipecat``."""
    from respond_rig import PIPECAT_INCREMENT, make_rig
    marker = request.node.get_closest_marker("needs_increment")
    if request.param == "pipecat" and marker is not None and marker.args[0] > PIPECAT_INCREMENT:
        pytest.skip(f"needs increment {marker.args[0]} of the Pipecat LLM pipeline")
    return lambda **kw: make_rig(request.param, **kw)


@pytest.fixture(autouse=True)
def _research_checkpoint_db(monkeypatch, tmp_path):
    """Research checkpoints never land in the user's cache."""
    from cabin.agents.lc import store
    monkeypatch.setattr(store, "DEFAULT_PATH", tmp_path / "research-checkpoints.sqlite")


@pytest.fixture
def frozen_clock(monkeypatch):
    """One instant for every system prompt a test builds, so two stacks compared in one test agree on the clock."""
    import datetime as dt
    fixed = dt.datetime(2026, 1, 15, 9, 30, tzinfo=dt.timezone.utc)
    monkeypatch.setattr("cabin.tools.local_now", lambda v: fixed)
    return fixed
