"""A LiveKit Cloud room beside the car's own audio, so a phone or browser can talk to the same agent.

    room mic -> RoomAudioSource -> VAD -> room STT -> wake gate -> EngineBridge -> RoomTurnGate -> engine
    engine sentences -> ... -> PlayerSink -> RoomSink -> room audio track (the car speaker plays as before)

The room connection is its own object (``RoomService``) because it outlives both pipelines and is shared
by them: the listener feeds it room audio, the speaker's ``RoomSink`` publishes into it. A failed join or
a dropped connection is retried with backoff and never touches the car.

Car priority is enforced by ``RoomTurnGate``: a room turn starts only while the engine is idle, and while
the engine runs a turn the car started, room speech and room text are ignored (and logged).
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import deque
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from typing import Protocol

from pipecat.audio.utils import create_stream_resampler
from pipecat.frames.frames import (
    CancelFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    TranscriptionFrame,
    TTSAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.utils.time import time_now_iso8601

from ..config import Settings
from ..telemetry import otel
from .frontend import build_frontend
from .listener import (
    HEARTBEAT_MONITOR_S,
    HEARTBEAT_PERIOD_S,
    SAMPLE_RATE,
    EngineAudioSource,
    EngineBridge,
    ErrorLogger,
    Listener,
)

log = logging.getLogger("pipeline.room")

IDENTITY = "nova-cabin"
DEFAULT_ROOM = "nova-cabin"
OUT_RATE = 48000                     # the published track; TTS audio is resampled to it
OUT_FRAME_MS = 20
CAPTION_TOPIC = "nova.caption"
CONNECT_TIMEOUT_S = 20.0
BACKOFF_MIN_S = 1.0
BACKOFF_MAX_S = 30.0
PENDING_TURN_S = 2.0                 # typed text takes at most this long to move the engine out of idle
PARTIAL_CAPTION_S = 0.15             # partial captions are sent at most this often
PREROLL_S = 0.5
MAX_TURN_S = 60.0
TEXT_STREAM_TOPIC = "lk.chat"
MEET_URL = "https://meet.livekit.io/custom"


def _flag(value: str, default: bool = False) -> bool:
    v = (value or "").strip().lower()
    if not v:
        return default
    return v in ("1", "true", "on", "yes")


def room_enabled(settings: Settings) -> bool:
    return _flag(settings.get("LIVEKIT_ROOM_ENABLED"), False)


def room_name(settings: Settings) -> str:
    return settings.get("LIVEKIT_ROOM", DEFAULT_ROOM)


def room_credentials(settings: Settings) -> tuple[str, str, str] | None:
    url, key, secret = (settings.get(k) for k in ("LIVEKIT_URL", "LIVEKIT_API_KEY", "LIVEKIT_API_SECRET"))
    return (url, key, secret) if url and key and secret else None


def make_token(settings: Settings, identity: str, room: str | None = None, *, ttl_hours: float = 6.0) -> str:
    """A join token (JWT) for ``room``; the API secret signs it and never leaves this function."""
    from livekit import api
    creds = room_credentials(settings)
    if creds is None:
        raise ValueError("LIVEKIT_URL, LIVEKIT_API_KEY and LIVEKIT_API_SECRET are needed")
    _, key, secret = creds
    grants = api.VideoGrants(room_join=True, room=room or room_name(settings), can_publish=True,
                             can_subscribe=True, can_publish_data=True)
    return (api.AccessToken(key, secret).with_identity(identity).with_name(identity)
            .with_grants(grants).with_ttl(timedelta(hours=ttl_hours)).to_jwt())


def meet_url(livekit_url: str, token: str) -> str:
    from urllib.parse import urlencode
    return f"{MEET_URL}?{urlencode({'liveKitUrl': livekit_url, 'token': token})}"


# ── the connection ───────────────────────────────────────────────────────────────────

class RoomLink(Protocol):
    """One connection to the room. The service sets the four callbacks before ``connect``."""

    on_audio: Callable[[str, bytes], None]            # (identity, PCM16 16 kHz mono) of a remote microphone
    on_text: Callable[[str, str], None]               # (identity, text) typed in the room
    on_gone: Callable[[str], None]                    # a remote participant left
    on_disconnected: Callable[[], None]               # the connection was lost

    async def connect(self) -> None: ...
    async def disconnect(self) -> None: ...
    async def publish_audio(self, pcm: bytes) -> None: ...      # PCM16 ``OUT_RATE`` mono; waits for room in the track
    def clear_audio(self) -> None: ...
    async def send_data(self, payload: bytes, *, reliable: bool) -> None: ...


class LiveKitLink:
    """``RoomLink`` over the LiveKit Python SDK."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._room = None
        self._source = None
        self._readers: dict[str, asyncio.Task] = {}
        self.on_audio = lambda identity, pcm: None
        self.on_text = lambda identity, text: None
        self.on_gone = lambda identity: None
        self.on_disconnected = lambda: None

    async def connect(self) -> None:
        from livekit import rtc
        creds = room_credentials(self._settings)
        if creds is None:
            raise ValueError("LiveKit credentials are not set")
        url = creds[0]
        token = make_token(self._settings, IDENTITY)
        room = rtc.Room()
        self._room = room
        room.on("track_subscribed", self._track_subscribed)
        room.on("track_unsubscribed", lambda track, pub, p: self._stop_reader(p.identity))
        room.on("participant_disconnected", lambda p: (self._stop_reader(p.identity), self.on_gone(p.identity)))
        room.on("data_received", self._data_received)
        room.on("disconnected", lambda *_: self.on_disconnected())
        room.register_text_stream_handler(TEXT_STREAM_TOPIC, self._text_stream)
        await room.connect(url, token, options=rtc.RoomOptions(auto_subscribe=True))
        self._source = rtc.AudioSource(OUT_RATE, 1, queue_size_ms=1000)
        track = rtc.LocalAudioTrack.create_audio_track("nova", self._source)
        await room.local_participant.publish_track(
            track, rtc.TrackPublishOptions(source=rtc.TrackSource.SOURCE_MICROPHONE))
        for participant in list(room.remote_participants.values()):
            for pub in participant.track_publications.values():
                if pub.track is not None and pub.kind == rtc.TrackKind.KIND_AUDIO:
                    self._track_subscribed(pub.track, pub, participant)

    async def disconnect(self) -> None:
        for identity in list(self._readers):
            self._stop_reader(identity)
        room, self._room, self._source = self._room, None, None
        if room is not None:
            try:
                await room.disconnect()
            except Exception:                                        # noqa: BLE001
                log.debug("room disconnect failed", exc_info=True)

    def _track_subscribed(self, track, publication, participant) -> None:
        from livekit import rtc
        if track.kind != rtc.TrackKind.KIND_AUDIO or participant.identity in self._readers:
            return
        stream = rtc.AudioStream(track, sample_rate=SAMPLE_RATE, num_channels=1)
        self._readers[participant.identity] = asyncio.ensure_future(self._read(stream, participant.identity))

    def _stop_reader(self, identity: str) -> None:
        task = self._readers.pop(identity, None)
        if task is not None:
            task.cancel()

    async def _read(self, stream, identity: str) -> None:
        try:
            async for event in stream:
                self.on_audio(identity, event.frame.data.tobytes())
        except asyncio.CancelledError:
            raise
        except Exception:                                            # noqa: BLE001
            log.exception("room audio from %s ended", identity)
        finally:
            await stream.aclose()

    def _data_received(self, packet) -> None:
        if packet.topic == CAPTION_TOPIC or packet.participant is None:
            return
        text = parse_text_message(packet.data)
        if text:
            self.on_text(packet.participant.identity, text)

    async def _text_stream(self, reader, identity: str) -> None:
        try:
            text = (await reader.read_all()).strip()
        except Exception:                                            # noqa: BLE001
            log.exception("room chat stream failed")
            return
        if text:
            self.on_text(identity, text)

    async def publish_audio(self, pcm: bytes) -> None:
        from livekit import rtc
        source = self._source
        if source is None or not pcm:
            return
        frame = rtc.AudioFrame(pcm, OUT_RATE, 1, len(pcm) // 2)
        await source.capture_frame(frame)

    def clear_audio(self) -> None:
        if self._source is not None:
            self._source.clear_queue()

    async def send_data(self, payload: bytes, *, reliable: bool) -> None:
        if self._room is not None:
            await self._room.local_participant.publish_data(payload, reliable=reliable, topic=CAPTION_TOPIC)


def parse_text_message(data: bytes) -> str:
    """Chat text from a data packet: plain UTF-8, or JSON with a ``text`` field."""
    try:
        raw = data.decode("utf-8").strip()
    except UnicodeDecodeError:
        return ""
    if raw.startswith("{"):
        try:
            msg = json.loads(raw)
        except ValueError:
            return raw
        if isinstance(msg, dict):
            return str(msg.get("text") or "").strip() if msg.get("type", "text") in ("text", "chat", "user_text") else ""
    return raw


# ── car priority ─────────────────────────────────────────────────────────────────────

class RoomTurnGate:
    """The engine as the room's bridge sees it. A room turn starts only while the engine is idle; while the
    engine runs a turn the car started, ``state`` reads ``busy`` and every call that would act on that turn
    is refused. Barge-in is available to the room only over a reply to a room turn, and only with ``barge_in``."""

    handsfree = True
    voice_ok = True

    def __init__(self, engine, *, wake_required: Callable[[], bool] = lambda: False,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self._engine = engine
        self._wake = wake_required
        self._clock = clock
        self._mine = False
        self._pending_until = 0.0         # typed text claimed the engine but its turn has not started yet

    @property
    def owns_turn(self) -> bool:
        if self._engine.state != "idle":
            self._pending_until = 0.0
        elif self._clock() >= self._pending_until:
            self._mine = False
        return self._mine

    @property
    def state(self) -> str:
        s = self._engine.state
        return s if s == "idle" or self.owns_turn else "busy"

    @property
    def barge_in(self) -> bool:
        return bool(self._engine.barge_in)

    def wake_required(self) -> bool:
        return self._wake()

    def accepting_turns(self) -> bool:
        return self.state in ("idle", "listening") or self.barge_in

    def voice_opens_turn(self) -> bool:
        """Room speech heard while idle opens a turn; push-to-talk governs only the cabin microphone."""
        return self.handsfree and self.voice_ok

    def voice_barges_in(self) -> bool:
        """Room speech may interrupt only a reply to a room turn, and only with ``barge_in``."""
        return self.barge_in and self.voice_ok

    def emit(self, kind: str, value: object) -> None:
        if self.owns_turn:
            self._engine.emit(kind, value)

    def voice_started(self) -> None:
        if self._engine.state == "idle":
            self._mine = True                    # listening begins now, so the state change claims it
            self._engine.voice_started(remote=True)
        elif self.owns_turn:
            self._engine.voice_started(remote=True)

    def voice_stopped(self) -> None:
        if self.owns_turn:
            self._engine.voice_stopped()

    def voice_barge_in(self) -> None:
        if self.owns_turn:
            self._engine.voice_barge_in(remote=True)

    def voice_dropped(self) -> None:
        if self.owns_turn:
            self._engine.voice_dropped()

    def voice_respond(self, text: str) -> bool:
        if not self.owns_turn:
            log.info("room speech ignored, the car has the turn (engine %s): %r", self._engine.state, text[:60])
            return False
        return self._engine.voice_respond(text) is not False

    def submit_text(self, text: str) -> bool:
        if self._engine.state == "idle":
            self._mine, self._pending_until = True, self._clock() + PENDING_TURN_S
        elif not self.owns_turn:
            log.info("room text ignored, the car has the turn (engine %s): %r", self._engine.state, text[:60])
            return False
        self._engine.submit_text(text)
        return True


# ── room speech to text ──────────────────────────────────────────────────────────────

class RoomSTT(FrameProcessor):
    """Whole-utterance recogniser for the room: audio between the VAD's start and stop goes to
    ``transcribe`` (``pcm16 -> text``, the same Parakeet the car falls back to) on a worker thread."""

    def __init__(self, transcribe: Callable[[bytes], str], **kwargs) -> None:
        super().__init__(**kwargs)
        self._transcribe = transcribe
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="room-stt")
        self._rolling = bytearray()
        self._turn: bytearray | None = None
        self._tasks: set[asyncio.Task] = set()
        self.last_audio_at: float | None = None
        self.ready = True
        self.load_error = None

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, InputAudioRawFrame):
            self.last_audio_at = time.monotonic()
            if self._turn is not None:
                if len(self._turn) < MAX_TURN_S * SAMPLE_RATE * 2:
                    self._turn.extend(frame.audio)
            else:
                self._rolling.extend(frame.audio)
                del self._rolling[:-int(PREROLL_S * SAMPLE_RATE) * 2]
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            self._turn, self._rolling = bytearray(self._rolling), bytearray()
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            turn, self._turn = self._turn, None
            if turn:
                task = asyncio.create_task(self._recognise(bytes(turn)))
                self._tasks.add(task)
                task.add_done_callback(self._tasks.discard)
        elif isinstance(frame, (EndFrame, CancelFrame)):
            pending = list(self._tasks)
            if isinstance(frame, CancelFrame):
                for task in pending:
                    task.cancel()
            elif pending:
                await asyncio.gather(*pending, return_exceptions=True)
            self._pool.shutdown(wait=False)
        await self.push_frame(frame, direction)

    async def _recognise(self, pcm: bytes) -> None:
        loop = asyncio.get_running_loop()
        try:
            text = await loop.run_in_executor(self._pool, self._transcribe, pcm)
        except asyncio.CancelledError:
            raise
        except Exception:                                            # noqa: BLE001
            log.exception("room speech recognition failed")
            return
        if text and text.strip():
            await self.push_frame(TranscriptionFrame(text.strip(), "room", time_now_iso8601()))


def build_room_listener(settings: Settings, gate: RoomTurnGate, transcribe: Callable[[bytes], str]) -> Listener | None:
    """The room's listening pipeline, built from the car's own front end and bridge; None when it cannot be."""
    try:
        wake = _flag(settings.get("LIVEKIT_WAKE_REQUIRED"), False)
        front = build_frontend(settings, wake_required=lambda: wake)
        source, stt = EngineAudioSource(), RoomSTT(transcribe)
        bridge = EngineBridge(gate)
        pipeline = Pipeline([source, *front.before_stt, stt, *front.after_stt, bridge])
        params = PipelineParams(audio_in_sample_rate=SAMPLE_RATE, enable_metrics=False, enable_heartbeats=True,
                                heartbeats_period_secs=HEARTBEAT_PERIOD_S, heartbeats_monitor_secs=HEARTBEAT_MONITOR_S)
        worker = PipelineWorker(pipeline, params=params, observers=[ErrorLogger()], cancel_on_idle_timeout=False,
                              **otel.worker_kwargs("room"))
        otel.attach(worker, "room")
    except Exception:                                                # noqa: BLE001
        log.exception("could not build the room listener; the room is output and text only")
        return None
    return Listener(source, bridge, stt, worker, watchdog_s=0)


# ── output ───────────────────────────────────────────────────────────────────────────

class RoomOutput(Protocol):
    def publish_audio(self, pcm: bytes) -> None: ...
    def clear_audio(self) -> None: ...


class RoomSink(FrameProcessor):
    """After ``PlayerSink``: resamples the TTS audio to the published track's rate and hands it to the room."""

    def __init__(self, room: RoomOutput, **kwargs) -> None:
        super().__init__(**kwargs)
        self._room = room
        self._resampler = create_stream_resampler()

    async def process_frame(self, frame: Frame, direction: FrameDirection) -> None:
        await super().process_frame(frame, direction)
        if isinstance(frame, TTSAudioRawFrame):
            await self._publish(frame)
        elif isinstance(frame, InterruptionFrame):
            self._resampler = create_stream_resampler()
            self._room.clear_audio()
        await self.push_frame(frame, direction)

    async def _publish(self, frame: TTSAudioRawFrame) -> None:
        try:
            pcm = await self._resampler.resample(frame.audio, frame.sample_rate, OUT_RATE)
            if pcm:
                self._room.publish_audio(pcm)
        except Exception:                                            # noqa: BLE001
            log.exception("room sink failed on an audio chunk")


# ── the service ──────────────────────────────────────────────────────────────────────

class RoomService:
    """Joins the room, keeps it joined, and moves audio, text and captions between it and the engine."""

    def __init__(self, settings: Settings, engine, *, link_factory: Callable[[Settings], RoomLink] = LiveKitLink,
                 listener_factory: Callable[[RoomTurnGate], Listener | None] | None = None,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep, clock: Callable[[], float] = time.monotonic,
                 connect_timeout_s: float = CONNECT_TIMEOUT_S) -> None:
        self.settings, self.engine = settings, engine
        self._link_factory = link_factory
        self._listener_factory = listener_factory
        self._sleep, self._clock = sleep, clock
        self._connect_timeout_s = connect_timeout_s
        wake = _flag(settings.get("LIVEKIT_WAKE_REQUIRED"), False)
        self.gate = RoomTurnGate(engine, wake_required=lambda: wake)
        self.listener: Listener | None = None
        self.link: RoomLink | None = None
        self.retry_delays: list[float] = []
        self.joins = 0
        self._remote: str | None = None                  # the participant whose microphone is listened to
        self._lost = asyncio.Event()
        self._supervisor: asyncio.Task | None = None
        self._pump: asyncio.Task | None = None
        self._out: deque[bytes] = deque()
        self._out_ready = asyncio.Event()
        self._generation = 0
        self._tasks: set[asyncio.Task] = set()
        self._toasted = False
        self._reply = ""
        self._reply_final_sent = True
        self._reply_sent_at = -1e9
        self._reply_timer: asyncio.TimerHandle | None = None

    @property
    def connected(self) -> bool:
        return self.link is not None

    async def start(self) -> None:
        if self._listener_factory is not None:
            listener = self._listener_factory(self.gate)
            if listener is not None and await listener.start():
                self.listener = listener
        taps = getattr(self.engine, "event_taps", None)
        if taps is not None:
            taps.append(self.on_event)
        self._pump = asyncio.create_task(self._pump_audio())
        self._supervisor = asyncio.create_task(self._supervise())

    async def stop(self) -> None:
        taps = getattr(self.engine, "event_taps", None)
        if taps is not None and self.on_event in taps:
            taps.remove(self.on_event)
        if self._reply_timer is not None:
            self._reply_timer.cancel()
        for task in (self._supervisor, self._pump, *self._tasks):
            if task is not None:
                task.cancel()
        self._supervisor = self._pump = None
        link, self.link = self.link, None
        if link is not None:
            await link.disconnect()
        if self.listener is not None:
            await self.listener.stop()

    # ── connection ──

    async def _supervise(self) -> None:
        delay = BACKOFF_MIN_S
        while True:
            link = self._link_factory(self.settings)
            link.on_audio, link.on_text = self._on_audio, self._on_text
            link.on_gone, link.on_disconnected = self._on_gone, self._on_lost
            try:
                await asyncio.wait_for(link.connect(), self._connect_timeout_s)
            except asyncio.CancelledError:
                raise
            except Exception as e:                               # noqa: BLE001
                log.warning("room join failed (%s: %s); retrying in %.0fs", type(e).__name__, str(e)[:120], delay)
                self._join_failed()
                try:
                    await link.disconnect()
                except Exception:                                # noqa: BLE001
                    pass
                self.retry_delays.append(delay)
                await self._sleep(delay)
                delay = min(delay * 2, BACKOFF_MAX_S)
                continue
            delay = BACKOFF_MIN_S
            self._toasted = False
            self.joins += 1
            self._lost.clear()
            self.link = link
            log.info("joined LiveKit room %s as %s", room_name(self.settings), IDENTITY)
            await self._lost.wait()
            self.link, self._remote = None, None
            self._on_clear()
            try:
                await link.disconnect()
            except Exception:                                    # noqa: BLE001
                pass
            log.warning("room connection lost; rejoining")
            await self._sleep(delay)

    def _join_failed(self) -> None:
        if self._toasted:
            return
        self._toasted = True
        try:
            self.engine.emit("toast", "Room unavailable; the car keeps working")
        except Exception:                                        # noqa: BLE001
            log.exception("could not report the room failure")

    def _on_lost(self) -> None:
        self._lost.set()

    # ── input ──

    def _on_audio(self, identity: str, pcm: bytes) -> None:
        if self._remote is None:
            self._remote = identity
            log.info("listening to room participant %s", identity)
        if identity == self._remote and self.listener is not None:
            self.listener.push_pcm(pcm)

    def _on_gone(self, identity: str) -> None:
        if identity == self._remote:
            self._remote = None
            log.info("room participant %s left", identity)

    def _on_text(self, identity: str, text: str) -> None:
        if identity != IDENTITY:
            self.gate.submit_text(text)

    # ── output ──

    def publish_audio(self, pcm: bytes) -> None:
        if self.link is None:
            return
        self._out.append(pcm)
        self._out_ready.set()

    def clear_audio(self) -> None:
        self._generation += 1
        self._on_clear()
        if self.link is not None:
            try:
                self.link.clear_audio()
            except Exception:                                    # noqa: BLE001
                log.exception("could not clear the room track")

    def _on_clear(self) -> None:
        self._out.clear()

    async def _pump_audio(self) -> None:
        step = OUT_RATE * OUT_FRAME_MS // 1000 * 2
        while True:
            await self._out_ready.wait()
            self._out_ready.clear()
            while self._out:
                chunk, generation = self._out.popleft(), self._generation
                for i in range(0, len(chunk), step):
                    link = self.link
                    if link is None or generation != self._generation:
                        break
                    try:
                        await link.publish_audio(chunk[i:i + step])
                    except asyncio.CancelledError:
                        raise
                    except Exception:                            # noqa: BLE001
                        log.exception("room audio publish failed")
                        break

    # ── captions ──

    def on_event(self, kind: str, value: object) -> None:
        if kind == "user" and isinstance(value, dict):
            text = str(value.get("text") or "").strip()
            if text:
                self._caption("user", text, not value.get("partial", False))
        elif kind == "reply" and isinstance(value, str):
            self._reply_text(value.strip())
        elif kind == "state" and value == "idle":
            self._reply_end()

    def _reply_text(self, text: str) -> None:
        if not text:
            self._reply, self._reply_final_sent = "", True
            return
        self._reply, self._reply_final_sent = text, False
        now = self._clock()
        if now - self._reply_sent_at >= PARTIAL_CAPTION_S:
            self._reply_flush()
        elif self._reply_timer is None:
            self._reply_timer = asyncio.get_running_loop().call_later(PARTIAL_CAPTION_S, self._reply_flush)

    def _reply_flush(self) -> None:
        self._reply_timer = None
        if self._reply and not self._reply_final_sent:
            self._reply_sent_at = self._clock()
            self._caption("reply", self._reply, False)

    def _reply_end(self) -> None:
        if self._reply_timer is not None:
            self._reply_timer.cancel()
            self._reply_timer = None
        if self._reply and not self._reply_final_sent:
            self._reply_final_sent = True
            self._caption("reply", self._reply, True)

    def _caption(self, kind: str, text: str, final: bool) -> None:
        link = self.link
        if link is None:
            return
        payload = json.dumps({"type": kind, "text": text, "final": final}, ensure_ascii=False).encode()
        task = asyncio.ensure_future(self._send(link, payload, final))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    @staticmethod
    async def _send(link: RoomLink, payload: bytes, reliable: bool) -> None:
        try:
            await link.send_data(payload, reliable=reliable)
        except Exception:                                        # noqa: BLE001
            log.debug("caption not sent", exc_info=True)

    async def drain(self) -> None:
        """Wait for captions in flight."""
        while self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)


def build_room(settings: Settings, engine, *, link_factory=None, listener_factory=None) -> RoomService | None:
    """The room service, or None when the room is off or its keys are missing."""
    if not room_enabled(settings):
        return None
    if link_factory is None and room_credentials(settings) is None:
        log.warning("LIVEKIT_ROOM_ENABLED is on but LIVEKIT_URL / LIVEKIT_API_KEY / LIVEKIT_API_SECRET are not all set")
        return None
    if listener_factory is None:
        transcribe = _room_transcriber(engine)
        if transcribe is None:
            log.info("no local recogniser for the room; the room carries output and typed text only")
        else:
            listener_factory = lambda gate: build_room_listener(settings, gate, transcribe)    # noqa: E731
    return RoomService(settings, engine, link_factory=link_factory or LiveKitLink, listener_factory=listener_factory)


def _room_transcriber(engine) -> Callable[[bytes], str] | None:
    from ..providers.stt_parakeet import ParakeetSTT
    stt = getattr(engine, "stt", None)
    return stt.transcribe_sync if isinstance(stt, ParakeetSTT) else None


__all__ = ["RoomLink", "RoomService", "RoomSink", "RoomSTT", "RoomTurnGate", "LiveKitLink", "build_room",
           "build_room_listener", "make_token", "meet_url"]
