"""Conversation engine — runs on its own asyncio loop thread.

          ┌─────── speech onset (handsfree) / tap ───────┐
          ▼                                              │
  idle ─► listening ─► (endpoint) ─► thinking ─► speaking ─► idle
             ▲                          │            │
             └──── barge-in / tap ──────┴────────────┘

* Mic frames come from PortAudio, are VAD-gated, and stream to STT.
* The LLM streams text; complete sentences are synthesised while later ones
  are still generating, so speech starts after the first sentence.
* Tool calls run concurrently; each produces a card pushed to the UI.
* Talking over the assistant (or tapping the orb) cancels LLM, TTS and
  playback within one audio frame and starts listening.

UI updates leave through `emit(key, value)` (a Qt signal, so thread-safe).
"""
from __future__ import annotations

import asyncio
import collections
import contextlib
import contextvars
import datetime as dt
import json
import logging
import re
import time
from pathlib import Path
from typing import Awaitable, Callable

import httpx
import numpy as np
from driveos.config import LocationConfig

from . import frontend
from .reply_filter import ReplyFilter
from .audio import FRAME_MS, TTS_SR, VAD, Microphone, Player, VADConfig, resolve_device, to_pcm16
from .brain.barge import VERIFY_TIMEOUT_S, is_false_interruption
from .brain.compound import COMPOUND_HINT, outcome_from, merge_reply
from .brain.filler import DEFAULT_AFTER_MS, Filler, all_phrases
from .brain.freshness import label_stale, stamp
from .brain.guarantee import (ASK_PLACE, LET_ME_TRY, NUDGE, cant_first, needs_tool, rules_call,
                              tool_names, vet_sentence)
from .brain.sentences import split_sentences
from .brain.short_tts import ShortTTS, active_limit
from .config import Settings
from .memory.compaction import TOOL_RESULT_KEEP_CHARS, clip_tool_results
from .llm import ChatClient
from .providers.wake import WakeMatcher, split_phrases
from .services.info import Charging, Search, Weather
from .services.maps import Maps
from .prompt_prefix import (
    hint_note,
    neutralise_live_tags,
    prime_enabled,
    seal_live_context,
    stable_tool_order,
    static_prefix_enabled,
)
from .orchestra import OFFLINE_LINE, OFFLINE_REPEAT_S, is_ambiguous_failure, is_connection_error
from .stt import make_stt
from .telemetry import genai, otel
from .guard.classes import tool_class
from .tools import Toolbox, Vehicle, gather_tools, tool_result_json
from .tts import Speech, estimate_words, make_tts

log = logging.getLogger("engine")


def frame_level(frame: np.ndarray) -> float:
    """0..1 envelope of one mic frame, so the orb moves while a tap is open."""
    if frame.size == 0:
        return 0.0
    rms = float(np.sqrt(np.mean(np.square(np.asarray(frame, dtype=np.float32)))))
    return max(0.0, min(1.0, rms * 4.0))


def clean_for_speech(s: str) -> str:
    # Hide the internal history annotation even during incremental rendering.
    marker = "(interrupted by the driver)"
    s = s.replace("…" + marker, "").replace(marker, "")
    start = s.rfind("(")
    if start >= 0 and marker.startswith(s[start:]):
        s = s[:start].removesuffix("…")
    s = re.sub(r"[*_`#>|]", "", s)
    s = re.sub(r"\[(.*?)\]\(.*?\)", r"\1", s)
    s = re.sub(r"https?://\S+", "", s)
    return re.sub(r"\s+", " ", s).strip()


class Engine:
    MAX_ROUNDS = 5
    HISTORY = 18
    _spans = None
    _tel_failed = False
    supervisor = None                          # child-task supervisor (cabin/events.py installs it, start() runs it)
    _supervisor_task: asyncio.Task | None = None
    _offline_at: float | None = None           # when the offline line was last spoken
    _offline_clock: Callable[[], float] = staticmethod(time.monotonic)
    _pending_reason = ""                       # why the next state change happens (turn.state ``reason``)
    _turn_seq = 0
    _llm_exc: BaseException | None = None      # the last exception raised by the model call itself
    pipe_speaker = None                        # Pipecat speaking pipeline when VOICE_PIPELINE=pipecat
    room = None                                # LiveKit room service when LIVEKIT_ROOM_ENABLED
    room_link_factory = None                   # replaces the LiveKit connection (tests)
    sessions = None                            # remote session manager when SESSION_SERVER_ENABLED
    _remote_turn = False                       # the turn in progress began in the room, not at the car mic
    _level_tasks: list | None = None           # level tasks of the speech in progress
    _silent_until = 0.0
    # Defaults for an engine built without __init__ (tests); __init__ sets the real ones.
    _barge = None
    _said_text = False
    _filler_warm = None
    barge_verify_s = VERIFY_TIMEOUT_S
    filler = Filler(0)

    def __init__(self, cfg: Settings, emit: Callable[[str, object], None], cache: Path,
                 sim: bool = False, autopilot: bool = False, explicit_sim: bool | None = None) -> None:
        self.cfg = cfg
        self._emit_raw = emit
        self.emit = self._emit_traced
        self.event_taps: list[Callable[[str, object], None]] = []
        self._spans = None
        self._tel_failed = False
        self.cache = cache
        self.sim = sim
        # ``sim`` swaps in the offline providers and tour; ``explicit_sim`` (only ``--sim``) also simulates
        # the peripherals: the payment verifier and the GPS feed. Left unset it follows ``sim``.
        self.explicit_sim = sim if explicit_sim is None else explicit_sim
        self.autopilot_enabled = autopilot
        self.autopilot = None
        # The last card Nova produced, not the card on screen: it survives the turn-start clear on purpose
        # (payment receipt follow-up, memory de-duplication and the sim autopilot read it).
        self.last_card: dict | None = None
        self.nav_open = False
        self.loop: asyncio.AbstractEventLoop | None = None
        self.state = "idle"
        self._messages: list[dict] = []
        self.brain = None                      # Pipecat turn loop when LLM_PIPELINE=pipecat (owns the history then)
        self.flows = None                      # FlowRuntime when FLOWS_ENABLED=true (see cabin/flows)
        self._turn: asyncio.Task | None = None
        self._speaker: asyncio.Task | None = None
        self._speak_q: asyncio.Queue | None = None
        self._ctl_lock = asyncio.Lock()               # one interrupt / listen / typed-turn change at a time
        self._oot_tasks: set[asyncio.Task] = set()    # out-of-turn speakers holding the voice; a new turn cancels them
        self._oot_lock: asyncio.Lock | None = None   # out-of-turn speech on the Pipecat turn loop, one utterance at a time
        self._spoken = ""                      # text actually voiced this turn
        self.short_tts = ShortTTS()            # spoken-word count of this turn while the thermal step is engaged
        self.filler = Filler(cfg.num("FILLER_AFTER_MS", DEFAULT_AFTER_MS))
        self._filler_pcm: dict[str, bytes] = {}    # synthesised audio of each filler phrase
        self._filler_warm: asyncio.Task | None = None
        self._barge: BargeHold | None = None   # reply paused for speech whose transcript has not arrived yet
        self._said_text = False                # text of this turn was queued for speech before its tool round
        self._cant, self._cant_call, self._vet_first, self._turn_outcomes = False, None, False, []
        self._listen_session = None
        self.listener = None                   # Pipecat listening pipeline when VOICE_PIPELINE=pipecat
        self._listen_started = 0.0
        self._listen_armed_at = 0.0
        self._heard_speech = False
        self._tap_has_partial = False
        self._utterance_cut = False
        self._preroll: collections.deque = collections.deque()
        self._clean_active = False             # STT/pre-roll are fed the echo-cancelled stream
        self._clean_anchor = None              # last clean frame already consumed
        self._clean_raw_n = self._clean_n = 0  # raw / clean frames seen since the stream became active
        self._clean_failed = False
        self._clean_fe = None                  # front end the clean-stream state belongs to
        self._preroll_t: collections.deque = collections.deque()   # (capture time, pcm) for late starts
        self.PREROLL_KEEP_S = cfg.num("WAKE_WINDOW_S", 1.2) + 2.0
        # extension points card-action handlers keyed by action key,
        # ``async fn(payload) -> None``; turn intercepts ``async fn(text) -> bool`` run before the LLM
        # (True = handled, e.g. a spoken one-time code or an approval phrase that must never reach a model);
        # extra system-prompt lines appended by plugins.
        self.action_handlers: dict[str, Callable[[dict], Awaitable[None]]] = {}
        self.intercepts: list[Callable[[str], Awaitable[bool]]] = []
        self.system_extra: list[str] = []
        self.guard = None                      # tool-class gate and taint state (cabin/guard/plugin.py)
        self.speaker = None                    # SpeakerTagger: who is speaking, as a context line (brain/speaker_tag.py)
        self.planner = None
        self.memory = None
        self._primer_task: asyncio.Task | None = None
        self._keepalive_task = None
        self._ambient_task: asyncio.Task | None = None
        self._sealed_hint: str | None = None
        # shutdown seam: plugins append ``async fn() -> None``; stop() awaits them in reverse order
        self.closers: list[Callable[[], Awaitable[None]]] = []
        self._level_tick = 0
        self.handsfree = cfg.get("LISTEN_MODE", "handsfree").lower() == "handsfree"
        self.ptt = cfg.get("TALK_MODE", "handsfree").strip().lower() == "ptt"
        self.barge_in = cfg.flag("BARGE_IN", True)
        self.barge_verify_s = max(0.0, cfg.num("BARGE_VERIFY_S", VERIFY_TIMEOUT_S))
        self.wake = cfg.get("WAKE_WORD").lower().strip()
        # None: ask the front end when the transcript arrives (tests and typed turns).
        # A bool is the decision taken in _end_listen, while state is still "listening".
        self._wake_needed: bool | None = None
        self._from_tap = False
        self._turn_was_tap = False
        self._speaker_task: asyncio.Task | None = None
        self._playback_ended_at = 0.0
        self.vad = VAD(VADConfig(sensitivity=cfg.num("VAD_SENSITIVITY", 0.6),
                                 end_silence_ms=int(cfg.num("VAD_END_SILENCE_MS", 700))))
        if hasattr(self.vad, "stop"):
            async def _stop_vad() -> None:
                self.vad.stop()
            self.closers.append(_stop_vad)
        sim = LocationConfig()
        gasoline = cfg.get("VEHICLE_POWERTRAIN", "gasoline").lower() != "ev" and not cfg.get("KUKSA_DATABROKER_URL", "")
        self.vehicle = Vehicle(
            gasoline=gasoline, name=cfg.get("VEHICLE_NAME", "gasoline car" if gasoline else "battery electric car"), lat=cfg.num("VEHICLE_LAT", sim.fallback.lat),
            lon=cfg.num("VEHICLE_LON", sim.fallback.lon),
            place=cfg.get("VEHICLE_PLACE", sim.fallback_label),
            battery_pct=cfg.num("VEHICLE_BATTERY_PCT", 82), range_full_mi=cfg.num("VEHICLE_RANGE_FULL_MI", 310),
            cabin_temp_f=cfg.num("VEHICLE_CABIN_TEMP_F", 72))

    @property
    def messages(self) -> list[dict]:
        """The conversation history: the Pipecat ``LLMContext``'s own list when the Pipecat turn loop is on."""
        return self.brain.context.messages if self.brain is not None else self._messages

    @messages.setter
    def messages(self, value: list[dict]) -> None:
        if self.brain is not None:
            self.brain.context.set_messages(value)
        else:
            self._messages = value

    # ── lifecycle ────────────────────────────────────────────────
    async def start(self) -> None:
        self.loop = asyncio.get_running_loop()
        self.http = httpx.AsyncClient(timeout=min(10.0, self.cfg.num("HTTP_TIMEOUT_S", 10)), follow_redirects=True,
                                      limits=httpx.Limits(max_connections=20, max_keepalive_connections=10))
        if self.sim:
            from . import sim
            parts = sim.build(self)
            self.maps, self.search, self.weather = parts["maps"], parts["search"], parts["weather"]
            self.charging, self.llm, self.stt, self.tts = parts["charging"], parts["llm"], parts["stt"], parts["tts"]
        else:
            self.maps = Maps(self.cfg, self.http, self.cache)
            self.search = Search(self.cfg, self.http, self.cache)
            self.weather = Weather(self.cfg, self.http)
            self.charging = Charging(self.cfg, self.http, self.maps)
            conf = self.cfg.llm()
            self.llm = ChatClient(self.http, conf, cfg=self.cfg) if conf else None
            self.stt = make_stt(self.cfg, self.http)
            self.tts = make_tts(self.cfg, self.http)
            if self.cfg.get("LLM_PROVIDER", "").strip().lower() == "ollama":
                from .ollama_lifecycle import OllamaLifecycleManager

                self.ollama_lifecycle = OllamaLifecycleManager(
                    self.cfg,
                    on_status=lambda st: self.emit("ollama_status", st),
                )
                self.ollama_lifecycle.start_background()
                self.closers.append(self.ollama_lifecycle.close)
        self.tools = Toolbox(self.cfg, self.maps, self.search, self.weather, self.charging, self.vehicle)
        from . import plugins
        plugins.load(self)
        if self.supervisor is not None:
            self._supervisor_task = asyncio.ensure_future(self.supervisor.run())
        if self.memory:
            try:
                await self.memory.load()
            except Exception:
                log.exception("memory unavailable; continuing without it")
                self.memory = None
        try:
            from .brain import Planner
            from .brain.freshness import PROMPT_LINE
            from .brain.speculative import SpeculativePrefetch
            self.planner = Planner(self)
            self.speculative = SpeculativePrefetch(self.tools.run)
            self.system_extra.append(PROMPT_LINE)
        except Exception:                                            # noqa: BLE001
            log.exception("planner unavailable")
            self.planner = None
            self.speculative = None

        self.player = Player(resolve_device(self.cfg.get("AUDIO_OUTPUT_DEVICE"), kind="output"),
                             preroll_ms=self.cfg.num("TTS_PREROLL_MS", 650))
        self.player.gain = max(0.5, min(6.0, self.cfg.num("PLAYBACK_GAIN", self.player.gain)))
        from .audio import guard_loop_callback, mic_channel
        self.player.on_drained = guard_loop_callback(self.loop, lambda: self.loop.call_soon_threadsafe(self._on_drained))
        self.mic = Microphone(guard_loop_callback(self.loop, lambda f: self.loop.call_soon_threadsafe(self._on_frame, f)),
                              resolve_device(self.cfg.get("AUDIO_INPUT_DEVICE")),
                              channel=mic_channel(self.cfg.get("AUDIO_INPUT_DEVICE"), self.cfg.get("MIC_CHANNEL", "auto")))
        # STT_PROVIDER=nemotron: no batch recogniser; the Pipecat listener's streaming Nemotron is the only one.
        self.streaming_only = (self.cfg.get("STT_PROVIDER", "auto").lower() == "nemotron"
                               and self.cfg.get("VOICE_PIPELINE", "legacy").lower() == "pipecat"
                               and self.cfg.nemotron() is not None)
        self.voice_ok = self.mic.available and (self.stt is not None or self.streaming_only)
        if self.cfg.get("VOICE_PIPELINE", "legacy").lower() == "pipecat":
            await self._start_room()
            await self._start_sessions()
            if self.voice_ok:
                await self._start_listener()
            await self._start_speaker()
        if self.tts is not None and self.filler.after_s > 0:
            self._filler_warm = asyncio.ensure_future(self._warm_fillers())

        self.emit("providers", {
            "llm": f"{self.llm.label} · {self.llm.model}" if self.llm else "No LLM key",
            "stt": self.stt.label if self.stt else ("Nemotron (streaming)" if self.listener else "—"), "tts": self.tts.label if self.tts else "—",
            "maps": self.maps.label, "search": self.search.label,
            "mic": self.mic.available, "speaker": self.player.available, "voice": self.voice_ok,
            "handsfree": self.handsfree and not self.ptt, "sim": self.sim})
        self.emit("vehicle", self.vehicle.snapshot())
        if self.sim:
            from .sim import Autopilot
            self.autopilot = Autopilot(self)
            self.emit("toast", "Simulation mode — offline, no API keys in use")
            if self.autopilot_enabled:
                self.autopilot.start()
            else:
                self.emit("autopilot", {"running": False, "step": 0})
        elif not self.llm:
            self.emit("toast", "Add an LLM key to .env to talk to the assistant")
        elif not self.mic.available:
            self.emit("toast", "Microphone unavailable — use the keyboard")
        elif not self.stt and not self.listener:
            self.emit("toast", "Add a speech-to-text key (Deepgram, OpenAI or Groq) for voice")
        self._set_state("idle", "")
        self._ambient_task = asyncio.create_task(self._ambient())
        self.fire_primer()
        if not self.sim and prime_enabled(self.cfg) and self.cfg.get("LLM_PROVIDER") == "trt_edgellm":
            self._keepalive_task = asyncio.create_task(self._keep_prefix_warm())

    async def _keep_prefix_warm(self):
        while True:
            await asyncio.sleep(max(60, self.cfg.num("PREFIX_IDLE_S", 180)))
            if (self.state == "idle" and (self._turn is None or self._turn.done())
                    and not any(getattr(self, "thermal_flags", {}).values())
                    and (self._primer_task is None or self._primer_task.done())):
                self.fire_primer()

    async def _ambient(self) -> None:
        """Status-bar outside temperature, refreshed every 15 minutes."""
        while True:
            try:
                wx = await self.weather.forecast(self.vehicle.lat, self.vehicle.lon, 1)
                self.emit("outside", f"{wx['now']['temp']}{wx['unit']}")
            except Exception as e:                                   # noqa: BLE001
                log.info("ambient weather unavailable: %s", e)
            await asyncio.sleep(900)

    async def stop(self) -> None:
        self._stopping = True
        mic, player = getattr(self, "mic", None), getattr(self, "player", None)
        if mic is not None:
            mic.close()
        if player is not None:
            player.close()
        if self._keepalive_task is not None:
            self._keepalive_task.cancel()
            await asyncio.gather(self._keepalive_task, return_exceptions=True)
        if self._primer_task is not None:
            self._primer_task.cancel()
        if self._filler_warm is not None:
            self._filler_warm.cancel()
        if self._ambient_task is not None:
            self._ambient_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._ambient_task
            self._ambient_task = None
        if self.supervisor is not None:
            await self.supervisor.stop()
        await self._cancel_turn()
        default_timeout = float(self.cfg.num("SHUTDOWN_CLOSER_TIMEOUT_S", 15.0))
        for closer in reversed(self.closers):
            try:
                owner = getattr(closer, "__self__", None)
                timeout_s = float(
                    getattr(closer, "shutdown_timeout_s", getattr(owner, "shutdown_timeout_s", default_timeout))
                )
                await asyncio.wait_for(closer(), timeout_s)
            except Exception:                                        # noqa: BLE001
                log.exception("closer failed")
        try:
            from .trt_broker.client import close_shared_clients
            await close_shared_clients()
        except Exception:                                            # noqa: BLE001
            log.exception("closing shared trt clients failed")
        await self.http.aclose()

    # ── state ────────────────────────────────────────────────────
    def _tel_call(self, name: str, *args, **kw):
        """Call a telemetry method; any failure is logged once and ignored."""
        try:
            tel = getattr(self, "telemetry", None)
            if tel is not None:
                return getattr(tel, name)(*args, **kw)
        except Exception:                                            # noqa: BLE001
            if not self._tel_failed:
                self._tel_failed = True
                log.exception("telemetry disabled for this run after an error")
        return None

    def _emit_traced(self, k: str, v: object) -> None:
        if not self._tel_failed:
            self._tel_call("event", k, v)
        self._emit_raw(k, v)
        for tap in tuple(self.event_taps):
            try:
                tap(k, v)
            except Exception:                                        # noqa: BLE001
                log.exception("event tap failed")

    def _span_begin(self, mark: str | None = "speech_end") -> None:
        self._turn_seq += 1
        self._spans = self._tel_call("turn") if not self._tel_failed else None
        if mark:
            self._mark(mark)

    def _mark(self, name: str, at: float | None = None, replace: bool = False) -> None:
        sp = self._spans
        if sp is None or self._tel_failed:
            return
        try:
            sp.mark(name, at=at, replace=replace)
        except Exception:                                            # noqa: BLE001
            if not self._tel_failed:
                self._tel_failed = True
                log.exception("telemetry disabled for this run after an error")

    async def _timed_tool(self, name: str, args: dict):
        """One tool call through the toolbox with its duration (and failure) reported to telemetry."""
        t = time.monotonic()
        guard = self.guard
        with genai.span_tool(name, tool_class(name)) as span:
            if guard is not None:
                allowed, why = guard.check(name)
                if not allowed:
                    span.policy("deny", why)
                    res = {"error": "blocked", "reason": why}
                    self._tel_call("tool", name, args, res, 0.0, error="blocked")
                    return res, None, None
            span.policy("allow")
            watch = self.filler.watch(name, said=self._turn_said, speak=self._speak_filler)
            try:
                spec = getattr(self, "speculative", None)
                out = await spec.consume(name, args) if spec is not None else None
                if out is None:
                    out = await self.tools.run(name, args)
            except Exception as e:                                   # noqa: BLE001
                self._tel_call("tool", name, args, None, time.monotonic() - t, error=str(e)[:200])
                raise
            finally:
                if watch is not None:
                    watch.cancel()
            res = out[0] if isinstance(out, tuple) else out
            err = res.get("error") if isinstance(res, dict) else None
            self._tel_call("tool", name, args, res, time.monotonic() - t, error=str(err)[:200] if err else None)
            return out

    def _turn_said(self) -> bool:
        """Whether anything of this turn has been spoken, or queued for speech, so a filler would talk over it."""
        brain = self.brain
        return bool(self._said_text or self._spoken.strip() or (brain is not None and brain.running and brain.speaking))

    async def _filler_audio(self, text: str) -> bytes:
        """PCM16 at TTS_SR of one phrase: the kept synthesis, or a fresh one (kept for next time)."""
        pcm = self._filler_pcm.get(text)
        if pcm is None and self.tts is not None:
            stream = getattr(self.tts, "synth_stream", None)
            if stream is not None:
                pcm = b"".join([c.pcm16 async for c in stream(text) if c.pcm16])
            else:
                pcm = (await self.tts.synth(text)).pcm16
            if pcm:
                self._filler_pcm[text] = pcm
        return pcm or b""

    async def _warm_fillers(self) -> None:
        """Synthesise every filler phrase once, in the background, so the first one starts without waiting for TTS."""
        try:
            for text in all_phrases():
                if self.tts is None:
                    return
                await self._filler_audio(text)
                await asyncio.sleep(0.2)
        except asyncio.CancelledError:
            raise
        except Exception as e:                                       # noqa: BLE001
            log.warning("filler phrases not cached: %s", e)

    def _release_player(self) -> None:
        release = getattr(self.player, "release", None)
        if release is not None:
            release()

    async def _speak_filler(self, text: str) -> bool:
        """Play one filler phrase on the player; it stays out of the history and the turn's spoken text."""
        if self.tts is None:
            return False
        pcm = await self._filler_audio(text)
        if not pcm:
            return False
        start = self.player.enqueue(pcm, final=True)
        self._track_level(start, start + len(pcm) / 2 / TTS_SR)
        return True

    async def _run_tools(self, calls: list[dict]):
        engine = self

        class _Timed:
            async def run(self, name, args):
                return await engine._timed_tool(name, args)
        out = await gather_tools(_Timed(), calls)
        self._mark("tools_done", replace=True)
        return out

    def session_id(self) -> str:
        """The id turn events carry: the tracing session while tracing is on, else the memory session."""
        sid = otel.session_id()
        if sid:
            return sid
        session = getattr(getattr(self, "memory", None), "session", None)
        return str(getattr(session, "id", "") or "")

    def turn_id(self) -> str:
        return str(getattr(getattr(self, "_spans", None), "turn_id", None) or self._turn_seq)

    def _set_state(self, s: str, caption: str | None = None, reason: str = "") -> None:
        prev, self.state = self.state, s
        if caption is not None:
            self.emit("caption", caption)
        self.emit("state", s)
        if s != prev:
            try:
                self._publish_turn_state(prev, s, reason or self._pending_reason)
            except Exception:                                        # noqa: BLE001
                log.debug("turn.state not published", exc_info=True)
            self._pending_reason = ""
        if s == "idle":
            self._remote_turn = False
            self.emit("level", 0.0)

    def _publish_turn_state(self, prev: str, state: str, reason: str) -> None:
        data = {"session_id": self.session_id(), "turn_id": self.turn_id(), "state": state, "prev": prev,
                "reason": reason}
        bus = getattr(self, "events", None)
        if bus is not None:
            bus.publish("turn.state", data)
        otel.span_event("nova.turn.state", data)

    # ── offline degradation ──────────────────────────────────────
    def llm_failed(self, error: BaseException) -> None:
        """A model call failed: a connection error (or an unexplained failure while the network is down) makes
        Nova say the offline line, at most once per ``OFFLINE_REPEAT_S``. Car commands stay with the rules."""
        if is_connection_error(error):
            self.offline_line(error)
        elif is_ambiguous_failure(error) and getattr(self, "http", None) is not None and self.loop is not None:
            asyncio.ensure_future(self._probe_offline(error))

    async def _probe_offline(self, error: BaseException) -> None:
        from .guard.egress import online
        try:
            if not await online(self.http):
                self.offline_line(error)
        except Exception:                                            # noqa: BLE001
            log.debug("connectivity probe failed", exc_info=True)

    def offline_line(self, error: BaseException | None = None) -> None:
        now = self._offline_clock()
        if self._offline_at is not None and now - self._offline_at < OFFLINE_REPEAT_S:
            return
        self._offline_at = now
        self._pending_reason = "degraded_offline"
        bus = getattr(self, "events", None)
        if bus is not None:
            bus.publish("runtime.health", {"child": "llm", "state": "down", "restarts": 0,
                                           "error": type(error).__name__ if error is not None else ""})
        # a fresh context: the line is out-of-turn speech even when the failure surfaced inside a turn
        task = asyncio.get_running_loop().create_task(self._say_offline(), context=contextvars.Context())
        self._oot_tasks.add(task)
        task.add_done_callback(self._oot_tasks.discard)

    async def _say_offline(self) -> None:
        deadline = time.monotonic() + 10.0
        while self._turn is not None and not self._turn.done() and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        with self.claim_voice() as free:
            if not free:
                self._offline_at = None                              # not spoken: the next failure may speak it
                return
            q: asyncio.Queue = asyncio.Queue()
            q.put_nowait(OFFLINE_LINE)
            q.put_nowait(None)
            await self._speak_loop(q)

    # ── Pipecat listening pipeline ───────────────────────────────
    async def _start_listener(self) -> None:
        """Switch listening to the Pipecat pipeline; on any failure the legacy path stays in charge."""
        from .frontend.aec import echo_mode
        try:
            software_aec = echo_mode(self.cfg) == "on"
        except Exception:                                            # noqa: BLE001
            software_aec = False
        if software_aec:
            # Software AEC runs in the legacy front end; the pipeline would only hear raw mic audio.
            log.info("software echo cancellation is active; listening stays on the legacy path")
            return
        from .pipeline.listener import build_listener
        stt = getattr(self, "stt", None)
        local_fn = getattr(stt, "transcribe_sync", None)
        orch = getattr(self, "orchestrator", None)
        on_tyto = orch.events.publish_tyto if orch is not None else None
        listener = build_listener(self.cfg, self, stt_provider=stt,
                                  fallback=local_fn if callable(local_fn) else None,
                                  on_failure=self._listener_failed, on_turn_audio=self._setup_speaker_tag(),
                                  on_tyto_window=on_tyto)
        if listener is None or not await listener.start():
            if getattr(self, "streaming_only", False):              # nothing to fall back to
                self.voice_ok = False
                log.error("Pipecat listener unavailable and no other recogniser; voice is off")
                self.emit("toast", "Streaming speech recognition unavailable; use the keyboard")
                return
            log.error("Pipecat listener unavailable; listening stays on the legacy path")
            self.emit("toast", "Streaming speech recognition unavailable; using the standard listener")
            return
        self.listener = listener
        self.closers.append(listener.stop)
        log.info("listening through the Pipecat pipeline")

    def _setup_speaker_tag(self):
        """The turn-audio callback for the listener when SPEAKER_TAG is on, else None."""
        if not self.cfg.flag("SPEAKER_TAG", False):
            return None
        from .brain.speaker_tag import DriveOSScorer, SpeakerTagger
        from .driver.paths import biometrics_home
        if self.speaker is None:
            self.speaker = SpeakerTagger(DriveOSScorer(biometrics_home(self)),
                                         driver_min=self.cfg.num("SPEAKER_TAG_DRIVER_MIN", 0.5),
                                         passenger_max=self.cfg.num("SPEAKER_TAG_PASSENGER_MAX", 0.3))
        tagger = self.speaker

        def _on_turn_audio(pcm: bytes):
            task = asyncio.ensure_future(tagger.score(pcm))
            self._speaker_task = task
            return task

        return _on_turn_audio

    def _listener_failed(self, listener) -> None:
        """The pipeline stopped processing audio: hand listening back to the legacy path."""
        if self.listener is not listener:
            return
        self.listener = None
        if listener.stop in self.closers:
            self.closers.remove(listener.stop)
        asyncio.ensure_future(listener.stop())
        if getattr(self, "streaming_only", False):                   # no legacy recogniser to use
            self.voice_ok = False
            log.error("Pipecat listener failed and there is no other recogniser; voice is off")
            self.emit("toast", "Streaming speech recognition stopped; use the keyboard")
            return
        log.error("Pipecat listener failed; listening is back on the legacy path")
        self.emit("toast", "Streaming speech recognition stopped; using the standard listener")
        self.voice_dropped()

    # ── LiveKit room ─────────────────────────────────────────────
    async def _start_room(self) -> None:
        """Join the LiveKit room beside the car audio; the room never blocks or fails startup."""
        try:
            from .pipeline.room import build_room
            room = build_room(self.cfg, self, link_factory=self.room_link_factory)
            if room is None:
                return
            await room.start()
        except Exception:                                            # noqa: BLE001
            log.exception("LiveKit room unavailable; the car audio is unaffected")
            return
        self.room = room
        self.closers.append(room.stop)

    # ── session server ───────────────────────────────────────────
    async def _start_sessions(self) -> None:
        """Serve remote clients (LAN browsers, same-device apps); a failure here never touches the car."""
        try:
            from .server.app import build_server
            server = build_server(self.cfg, self)
            if server is None:
                return
            await server.start()
        except Exception:                                            # noqa: BLE001
            log.exception("session server unavailable; the car audio is unaffected")
            return
        self.sessions = server.manager
        self.closers.append(server.stop)

    def _remote_outputs(self):
        """Where a copy of the speech goes besides the car speaker: the LiveKit room, the session server."""
        outs = [o for o in (self.room, self.sessions) if o is not None]
        if len(outs) > 1:
            from .server.session import AudioFanout
            return AudioFanout(*outs)
        return outs[0] if outs else None

    # ── Pipecat speaking pipeline ────────────────────────────────
    async def _start_speaker(self) -> None:
        """Route speech through the Pipecat output pipeline; on any failure the legacy speak path stays."""
        if self.tts is None:
            return
        from .pipeline.speaker import build_speaker
        brain = self._make_brain()
        speaker = build_speaker(self.cfg, self, on_failure=self._speaker_failed, speech_end=self._speech_end_stamp,
                                room=self._remote_outputs(), brain=brain)
        if speaker is None or not await speaker.start():
            log.error("Pipecat speaker unavailable; speech stays on the legacy path")
            self.emit("toast", "Streaming speech output unavailable; using the standard voice path")
            return
        if brain is not None:
            from .flows import flows_enabled
            flows_on = flows_enabled(self.cfg)
            brain.context.set_messages(self._messages)
            brain.flows_own_handlers = flows_on
            brain.bind_tools()
            self.brain = brain
            log.info("LLM_PIPELINE=pipecat: turns without rule actions or a forced tool call run through the Pipecat stages")
            if flows_on:
                from .flows import install as install_flows
                if await install_flows(self, brain) is None:
                    brain.flows_own_handlers = False
                    brain._bound = ()
                    brain.bind_tools()
        self.pipe_speaker = speaker
        self.closers.append(speaker.stop)
        log.info("speaking through the Pipecat pipeline")

    def _make_brain(self):
        mode = self.cfg.get("LLM_PIPELINE", "engine").lower()
        if mode != "pipecat":
            return None
        if self.sim:
            log.info("LLM_PIPELINE=pipecat: simulation mode has no provider; the engine loop answers")
            return None
        from .pipeline.brain import make_brain
        brain = make_brain(self)
        if brain is not None:
            service, hook = brain.llm, brain.llm.on_error

            def failed(error: BaseException) -> None:
                if hook is not None:
                    hook(error)
                self.llm_failed(error)
            service.on_error = failed
            service.health_bus = getattr(self, "events", None)
        return brain

    def _speech_end_stamp(self) -> float | None:
        bridge = getattr(self.listener, "bridge", None)
        return bridge.take_speech_end() if bridge is not None else None

    def _speaker_failed(self, speaker) -> None:
        """The pipeline stopped working: hand speech back to the legacy path."""
        if self.pipe_speaker is not speaker:
            return
        self.pipe_speaker = None
        if speaker.stop in self.closers:
            self.closers.remove(speaker.stop)
        self.emit("toast", "Streaming speech output stopped; using the standard voice path")
        asyncio.ensure_future(speaker.stop())

    def _piped(self) -> bool:
        sp = self.pipe_speaker
        return sp is not None and sp.active and self.tts is not None

    def _track_level(self, start: float, end: float) -> None:
        tasks = self._level_tasks
        if tasks is not None:
            tasks[:] = [t for t in tasks if not t.done()]
            tasks.append(asyncio.ensure_future(self._level_until(start, end)))

    def speaker_chunk(self, chunk) -> None:
        """One audio chunk of a sentence went to the player: same bookkeeping as the legacy stream path."""
        self._mark("tts_first_chunk")
        self._mark("first_audio", at=chunk.start)
        if chunk.first:
            if self.state != "speaking":
                self._set_state("speaking", "")
            self._spoken += " " + chunk.text
        self.emit("words", [(w, chunk.start + s, d) for w, s, d in chunk.words])
        self._track_level(chunk.start, chunk.start + chunk.duration)

    def speaker_error(self, text: str, error: Exception | None, first: bool) -> None:
        """The provider failed. Before any audio: tell the driver, write the provider off, let the avatar
        talk silently at a natural pace (as the legacy path does)."""
        if not first:
            return
        if error is not None:
            self.emit("toast", f"Voice unavailable: {str(error)[:60]}")
            self.tts = None
        dur = max(0.8, len(text.split()) / 2.7)
        start = max(time.monotonic(), self._silent_until)
        self._silent_until = start + dur
        if self.state != "speaking":
            self._set_state("speaking", "")
        self._spoken += " " + text
        sp = _SilentSpeech(text, dur)
        self.emit("words", [(w, start + s, d) for w, s, d in sp.words])
        self._track_level(start, start + dur)

    def _on_frame_listener(self, frame: np.ndarray) -> None:
        chunks = self._mic_chunks(frame)
        if self.state == "listening":
            self._level_tick += 1
            if self._level_tick % 2 == 0:
                self.emit("level", frame_level(frame))
            if not self._heard_speech and time.monotonic() - self._listen_armed_at > 7.0:
                if getattr(self.listener, "has_tap_audio", lambda: False)():
                    self._heard_speech = True
                    self.listener.end_utterance()
                else:
                    self._abort_listen("")
        playback_db = self.player.level_db if self.player.playing else None
        for pcm in chunks:
            self.listener.push_pcm(pcm, playback_db)
        if (self.state == "listening" and self._heard_speech and not self._utterance_cut
                and time.monotonic() - self._listen_started > self.vad.cfg.max_utterance_s):
            self._utterance_cut = True
            self.listener.end_utterance()

    def _elicitation_open(self) -> bool:
        """True while a confirmation gate or HITL elicitation prompt is awaiting the driver's voice/tap reply."""
        broker = getattr(getattr(self, "orchestrator", None), "broker", None)
        if broker is not None and getattr(broker, "is_pending", False):
            return True
        gate = getattr(self, "google_gate", None)
        if gate is None:
            return False
        if getattr(gate, "is_pending", False):
            return True
        pending = getattr(gate, "_pending", None)
        return pending is not None and not pending.done()

    def _resolve_elicitation_voice(self, text: str) -> bool:
        """Try resolving an active elicitation or Google gate synchronously from spoken text."""
        broker = getattr(getattr(self, "orchestrator", None), "broker", None)
        if broker is not None:
            fn = getattr(broker, "try_resolve_voice", None)
            if callable(fn) and fn(text):
                return True
        gate = getattr(self, "google_gate", None)
        if gate is not None:
            fn = getattr(gate, "try_resolve_voice", None)
            if callable(fn) and fn(text):
                return True
        return False

    def accepting_turns(self) -> bool:
        """Whether speech now could start a turn: mirrors what the bridge does with a speech start."""
        if self._elicitation_open():
            return self.voice_ok
        if self.state == "listening":
            return True
        if self.state == "idle":
            return self.voice_opens_turn()
        return self.voice_barges_in()

    def wake_required(self) -> bool:
        if self._from_tap:
            return False
        try:
            return bool(frontend.wake_required())
        except Exception:                                            # noqa: BLE001
            return True

    def voice_opens_turn(self) -> bool:
        """True when speech heard while idle may open a turn. Push-to-talk needs a tap first, except
        in the follow-up window or while a checkout, code or confirmation is open."""
        if not (self.handsfree and self.voice_ok):
            return False
        if not self.ptt:
            return True
        return self._ptt_carve_out()

    def voice_barges_in(self) -> bool:
        """True when speech over Nova's reply may interrupt it. Push-to-talk leaves that to a tap,
        except in the follow-up window or while a checkout, code or confirmation is open."""
        if not (self.barge_in and self.voice_ok):
            return False
        return self._ptt_carve_out() if self.ptt else True

    def _ptt_carve_out(self) -> bool:
        from .frontend.plugin import followup, otp_pending
        return otp_pending(self) or followup(self)

    def voice_started(self, remote: bool = False) -> None:
        self._user_activity("you spoke")
        if self.speaker is not None and self.state in ("idle", "listening"):
            self.speaker.reset()
        if self.state == "idle":
            self._remote_turn = remote
            self._begin_listen(heard=True)
        elif self.state == "listening":
            self._heard_speech = True

    def voice_stopped(self) -> None:
        """Speech ended; recognition is still finishing."""
        if self.state != "listening":
            return
        self._turn_was_tap = bool(self._from_tap)
        self._from_tap = False
        self._span_begin()
        self._set_state("thinking", "Thinking")

    def voice_barge_in(self, remote: bool = False) -> None:
        self._user_activity("you spoke")
        if self._elicitation_open():
            player = getattr(self, "player", None)
            if player is not None and player.playing:
                player.flush()
            return
        if self._hold_reply(remote):
            return
        log.info("barge-in")
        self._remote_turn = remote
        asyncio.ensure_future(self._barge_in())

    # ── pause, verify, then resume or cancel ─────────────────────
    @property
    def barge_holding(self) -> bool:
        return self._barge is not None

    def _hold_reply(self, remote: bool = False, onset_t: float = 0.0, own_stt: bool = False) -> bool:
        """Pause the reply for speech over it and wait for the transcript; False when the reply must be cancelled
        at once (nothing audible to pause, or verification is off)."""
        hold = self._barge
        if hold is not None:                      # the driver kept talking: the verification clock stops
            if hold.timer is not None:
                hold.timer.cancel()
                hold.timer = None
            hold.stopped = None
            return True
        if (self.barge_verify_s <= 0 or self.state != "speaking" or not self.player.playing
                or not hasattr(self.player, "pause")):
            return False
        if not self.player.pause():
            return False
        self._barge = hold = BargeHold(remote, onset_t)
        if own_stt:                                # no listener pipeline: the engine recognises the speech itself
            self._open_hold_session(hold)
        hold.paused_at_s = getattr(self.player, "position_s", 0.0)
        log.info("barge-in: reply paused at %.2fs, waiting for the transcript", hold.paused_at_s)
        return True

    def _open_hold_session(self, hold: BargeHold) -> None:
        async def partial(_text: str) -> None:
            return None
        hold.session = self.stt.session(partial)
        if hold.onset_t > 0.0:
            since = hold.onset_t - self.ONSET_LEAD_S - 1e-6
            lead = [p for t, p in self._preroll_t if t >= since]
        else:
            lead = list(self._preroll)
        for p in lead:
            asyncio.ensure_future(hold.session.feed(p))

    def _hold_frame(self, hold: BargeHold, chunks: list[bytes], ev: str | None) -> None:
        """Legacy mic path while a reply is paused: feed the recogniser, and finish it when the speech ends."""
        if hold.session is None or hold.finishing:
            return
        if ev == "start":
            self._hold_reply()
        if not hold.finishing:
            for pcm in chunks:
                asyncio.ensure_future(hold.session.feed(pcm))
        if not hold.finishing and (ev == "end" or time.monotonic() - hold.started > self.vad.cfg.max_utterance_s):
            hold.finishing = True
            self.voice_barge_stopped()
            asyncio.ensure_future(self._hold_finish(hold))

    async def _hold_finish(self, hold: BargeHold) -> None:
        audio_s = time.monotonic() - hold.started
        try:
            text = await hold.session.finish()
        except Exception as e:                                       # noqa: BLE001
            log.warning("stt failed on paused speech: %s", e)
            text = ""
        if self._barge is hold:
            self.voice_barge_final(text, audio_s)

    def voice_barge_stopped(self) -> None:
        """The speech that paused the reply ended; resume if no transcript follows in ``barge_verify_s``."""
        hold = self._barge
        if hold is None:
            return
        hold.stopped = time.monotonic()
        if hold.timer is not None:
            hold.timer.cancel()
        hold.timer = asyncio.ensure_future(self._barge_expire(hold))

    async def _barge_expire(self, hold: BargeHold) -> None:
        await asyncio.sleep(self.barge_verify_s)
        if self._barge is hold:
            hold.timer = None
            self._barge_resume(f"no transcript within {self.barge_verify_s:.1f}s")

    def voice_barge_final(self, text: str, audio_s: float | None = None) -> bool:
        """The transcript of the speech that paused the reply: resume it for a false interruption, else cancel it
        and answer the text. False when no reply is paused (the caller handles the transcript as a normal turn)."""
        hold = self._barge
        if hold is None:
            return False
        if hold.timer is not None:
            hold.timer.cancel()
            hold.timer = None
        if self._elicitation_open() and self._resolve_elicitation_voice(text):
            self._barge = None
            player = getattr(self, "player", None)
            if player is not None and player.playing:
                player.flush()
            self.emit("user", {"text": text, "partial": False})
            return True
        if is_false_interruption(text, audio_s):
            self._barge_resume(f"false interruption {text.strip()!r}")
        else:
            self._barge = None
            log.info("barge-in confirmed (%d chars): reply cancelled", len(text.strip()))
            asyncio.ensure_future(self._barge_commit(text, hold))
        return True

    def _barge_resume(self, why: str) -> None:
        hold, self._barge = self._barge, None
        if hold is None:
            return
        held = self.player.resume()
        log.info("barge-in: reply resumed after %.2fs (%s)", held, why)

    def _drop_hold(self) -> None:
        hold, self._barge = self._barge, None
        if hold is not None and hold.timer is not None:
            hold.timer.cancel()

    async def _barge_commit(self, text: str, hold: BargeHold) -> None:
        text = self._wake_filtered(text)
        if text is None:
            self._barge = hold                     # a request without the wake phrase does not interrupt
            self._barge_resume("wake phrase missing")
            return
        await self._cancel_turn()
        self._remote_turn = hold.remote
        self._from_tap = False
        self._span_begin()
        self._set_state("thinking", "Thinking")
        if len(re.sub(r"[^\w]", "", text)) < 2 or not self.voice_respond(text):
            self.emit("user", {"text": "", "partial": False})
            self._set_state("idle", "")

    def _wake_filtered(self, text: str) -> str | None:
        """``text`` without the wake phrase, or None when one is needed and missing. The Pipecat listener's wake gate
        has already done this for its transcripts."""
        if self.listener is not None or not self.wake:
            return text
        try:
            needed = bool(frontend.wake_required())
        except Exception:                                            # noqa: BLE001
            needed = True
        if not needed:
            return text
        ok, out = WakeMatcher(split_phrases(self.wake)).match(text)
        return out if ok else None

    def voice_respond(self, text: str) -> bool:
        """True when ``text`` started a turn or resolved an open confirmation gate."""
        if self._elicitation_open():
            if self._resolve_elicitation_voice(text):
                self._from_tap = False
                self.emit("user", {"text": text, "partial": False})
                if self._turn is None or self._turn.done():
                    self._set_state("idle", "")
                return True
            if self._turn is not None and not self._turn.done():
                return False
        if self.state == "listening":
            self.voice_stopped()
        if self.state != "thinking" or (self._turn is not None and not self._turn.done()):
            return False                                             # typed or cancelled meanwhile
        self._turn_was_tap = self._turn_was_tap or bool(self._from_tap)
        self._from_tap = False
        self._mark("stt_done")
        self.emit("user", {"text": text, "partial": False})
        self._turn = asyncio.create_task(self._respond(text))
        return True

    def voice_dropped(self) -> None:
        if self.state not in ("listening", "thinking") or (self._turn is not None and not self._turn.done()):
            return
        self._from_tap = False
        self.emit("user", {"text": "", "partial": False})
        self._set_state("idle", "")

    # ── audio frames (event-loop thread) ─────────────────────────
    def _on_frame(self, frame: np.ndarray) -> None:
        if getattr(self, "_stopping", False):
            return
        if self.listener is not None:
            self._on_frame_listener(frame)
            return
        playing = self.player.playing
        ev, level = self.vad.update(frame, self.player.level_db if playing else None)
        chunks = self._mic_chunks(frame)
        for pcm in chunks:
            self._preroll.append(pcm)
        while len(self._preroll) > self.vad.cfg.preroll_ms // FRAME_MS:
            self._preroll.popleft()
        t_frame = getattr(frame, "t", 0.0) or time.monotonic()
        for pcm in chunks:
            self._preroll_t.append((t_frame, pcm))
        while self._preroll_t and self._preroll_t[0][0] < t_frame - self.PREROLL_KEEP_S:
            self._preroll_t.popleft()

        st = self.state
        if st == "listening":
            self._level_tick += 1
            if self._level_tick % 2 == 0:
                self.emit("level", frame_level(frame))
            if self._listen_session is not None:
                for pcm in chunks:
                    asyncio.ensure_future(self._listen_session.feed(pcm))
            if ev == "start":
                self._heard_speech = True
            if self._heard_speech and (ev == "end" or
                                       time.monotonic() - self._listen_started > self.vad.cfg.max_utterance_s):
                self._end_listen()
            elif not self._heard_speech and time.monotonic() - self._listen_armed_at > 7.0:
                if self._from_tap and self._tap_has_partial:
                    self._end_listen()
                else:
                    self._abort_listen("")
        elif st == "idle":
            if ev == "start" and self.voice_opens_turn():
                self._user_activity("you spoke")
                self._begin_listen(heard=True, onset_t=getattr(self.vad, "last_onset_t", 0.0))
        elif st in ("thinking", "speaking"):
            hold = self._barge
            if hold is not None:
                self._hold_frame(hold, chunks, ev)
            elif ev == "start" and self._elicitation_open() and self.voice_ok:
                self._user_activity("you spoke")
                onset = getattr(self.vad, "last_onset_t", 0.0)
                player = getattr(self, "player", None)
                if player is not None and player.playing:
                    player.flush()
                self._barge = hold = BargeHold(self._remote_turn, onset)
                self._open_hold_session(hold)
            elif ev == "start" and self.voice_barges_in():
                self._user_activity("you spoke")
                onset = getattr(self.vad, "last_onset_t", 0.0)
                if not self._hold_reply(self._remote_turn, onset, own_stt=True):
                    log.info("barge-in")
                    asyncio.ensure_future(self._barge_in(onset))

    CLEAN_MAX_LAG = 10
    ONSET_LEAD_S = 0.3

    def _mic_chunks(self, frame: np.ndarray) -> list[bytes]:
        """PCM for STT and the pre-roll: echo-cancelled frames, in order, while software AEC is on.

        The clean stream trails the raw one by a frame or two and is consumed past the last frame
        taken, so each is used once. It falls back to the raw frame if it stalls or overflows."""
        fe = getattr(self.vad, "_frontend", None)
        clean = getattr(fe, "clean_frames", None)
        if fe is not self._clean_fe:
            self._clean_fe = fe
            self._clean_failed = False
            self._clean_active = False
        if clean is None or self._clean_failed or fe.stats.get("aec") != "on":
            self._clean_active = False
            return [to_pcm16(frame)]
        if not self._clean_active:
            self._clean_active = True
            self._clean_anchor = clean[-1] if clean else None
            self._clean_raw_n = self._clean_n = 0
        self._clean_raw_n += 1
        fresh, found = [], self._clean_anchor is None
        for c in reversed(list(clean)):
            if c is self._clean_anchor:
                found = True
                break
            fresh.append(c)
        fresh.reverse()
        if fresh:
            self._clean_anchor = fresh[-1]
            self._clean_n += len(fresh)
        if not found or self._clean_raw_n - self._clean_n > self.CLEAN_MAX_LAG:
            self._clean_failed = True
            log.warning("echo-cancelled mic stream stalled; using raw mic audio")
            return [to_pcm16(frame)]
        return [to_pcm16(c) for c in fresh]

    def _on_drained(self) -> None:
        self._playback_ended_at = time.monotonic()

    # ── listening ────────────────────────────────────────────────
    def _begin_listen(self, heard: bool, onset_t: float = 0.0) -> None:
        stale, self._listen_session = self._listen_session, None
        if stale is not None:
            asyncio.ensure_future(stale.cancel())
        self._clean_failed = False
        self._from_tap = not heard
        self._turn_was_tap = not heard
        self._utterance_cut = False
        self._set_state("listening", "Listening")
        self.emit("user", {"text": "", "partial": True})
        self.emit("reply", "")
        self._heard_speech = heard
        self._tap_has_partial = False
        self._listen_started = self._listen_armed_at = time.monotonic()

        async def partial(text: str) -> None:
            if self.state == "listening" and self._listen_session is session:
                if self._from_tap and any(c.isalnum() for c in text):
                    self._tap_has_partial = True
                self.emit("user", {"text": text, "partial": True})
                spec = getattr(self, "speculative", None)
                if spec is not None:
                    spec.on_partial(text)
        if self.listener is not None or self._remote_turn:
            if self.listener is not None and not heard:
                begin = getattr(self.listener, "begin_tap_listen", None)
                if callable(begin):
                    begin()
            return
        if getattr(self, "stt", None) is None:      # streaming-only, listener not up yet: nothing to listen with
            return
        session = self._listen_session = self.stt.session(partial)
        if onset_t > 0.0:
            since = onset_t - self.ONSET_LEAD_S - 1e-6
            lead = [p for t, p in self._preroll_t if t >= since]
        else:
            lead = list(self._preroll)
        for p in lead:
            asyncio.ensure_future(self._listen_session.feed(p))

    def _end_listen(self) -> None:
        session, self._listen_session = self._listen_session, None
        # Read the exemption while still listening. _from_voice runs after the
        # state has already moved to thinking, which is too late for a check
        # that looks at the current state.
        if self._from_tap:
            self._wake_needed = False
        else:
            try:
                self._wake_needed = bool(frontend.wake_required())
            except Exception:                                    # noqa: BLE001
                self._wake_needed = True
        self._from_tap = False
        self._span_begin()
        self._set_state("thinking", "Thinking")
        self._turn = asyncio.create_task(self._from_voice(session))

    def _abort_listen(self, toast: str) -> None:
        self._wake_needed = None
        self._from_tap = False
        if self.listener is not None:
            cancel = getattr(self.listener, "cancel_tap_listen", None)
            if callable(cancel):
                cancel()
        s, self._listen_session = self._listen_session, None
        if s:
            asyncio.ensure_future(s.cancel())
        self.emit("user", {"text": "", "partial": False})
        self._set_state("idle", "")
        if toast:
            self.emit("toast", toast)

    async def _from_voice(self, session) -> None:
        try:
            text = await session.finish()
            self._mark("stt_done")
        except Exception as e:                                       # noqa: BLE001
            log.warning("stt failed: %s", e)
            self.emit("toast", f"Speech recognition failed: {str(e)[:80]}")
            self._set_state("idle", "")
            return
        needed = self._wake_needed
        self._wake_needed = None
        if self.wake and needed is None:
            try:
                needed = bool(frontend.wake_required())
            except Exception:                                    # noqa: BLE001
                needed = True
        if self.wake and needed:
            ok, text = WakeMatcher(split_phrases(self.wake)).match(text)
            if not ok:
                self.emit("user", {"text": "", "partial": False})
                self._set_state("idle", "")
                return
        if len(re.sub(r"[^\w]", "", text)) < 2:
            self.emit("user", {"text": "", "partial": False})
            self._set_state("idle", "")
            return
        self.emit("user", {"text": text, "partial": False})
        await self._respond(text)

    async def _intercept(self, text: str) -> bool:
        for fn in self.intercepts:
            try:
                if await fn(text):
                    return True
            except Exception:                                        # noqa: BLE001
                log.exception("intercept failed")
        return False

    # ── public controls (thread-safe via call_soon_threadsafe) ───
    def _user_activity(self, why: str) -> None:
        if self.autopilot and not self.autopilot.paused and self.autopilot.task and not self.autopilot.task.done():
            self.autopilot.pause(why)

    def sim_next(self) -> None:
        if self.autopilot:
            self.autopilot.next()

    def sim_toggle(self) -> None:
        if self.autopilot:
            self.autopilot.toggle()

    def show_location_map(self) -> None:
        live = getattr(self, "live_map", None)
        if live is not None:
            live.show()
            return
        self.emit("map_open", True)
        self.emit("nav", {"name": "Current location", "eta": "—", "duration": "—",
                          "distance": "—", "arrival": "—"})

    def hide_location_map(self) -> None:
        live = getattr(self, "live_map", None)
        if live is not None:
            live.hide()
            return
        self.emit("map_open", False)

    def tap(self) -> None:
        self._user_activity("you tapped")
        st = self.state
        if st == "idle":
            if not self.voice_ok:
                self.emit("keyboard", True)
                return
            self._begin_listen(heard=False)
        elif st == "listening":
            if self._heard_speech or (self._from_tap and self._tap_has_partial):
                if self.listener is not None:
                    self.listener.end_utterance()
                else:
                    self._end_listen()
            elif self.listener is not None and getattr(self.listener, "has_tap_audio", lambda: False)():
                self._heard_speech = True
                self.listener.end_utterance()
            else:
                self._abort_listen("")
        else:
            asyncio.ensure_future(self._interrupt_to_idle(only_if_busy=True))

    def listen_now(self) -> None:
        """Start listening for the driver now, stopping any reply in progress. Never ends a listen already open."""
        self._user_activity("you tapped")
        st = self.state
        if st == "listening":
            return
        if st == "idle":
            if not self.voice_ok:
                self.emit("keyboard", True)
                return
            self._begin_listen(heard=False)
            return
        asyncio.ensure_future(self._listen_after_cancel())

    async def _listen_after_cancel(self) -> None:
        async with self._ctl_lock:
            if self.state == "listening":
                return
            if self.state != "idle":
                await self._cancel_turn()
            if self.voice_ok:
                self._begin_listen(heard=False)
            else:
                self._set_state("idle", "")
                self.emit("keyboard", True)

    @contextlib.contextmanager
    def claim_voice(self):
        """Out-of-turn speech takes the voice only from idle. Yields False when the engine is busy.
        On exit the state returns to idle only if it is still the speaking state this claim set."""
        if self.state != "idle":
            yield False
            return
        task = asyncio.current_task()
        if task is not None:
            self._oot_tasks.add(task)
        self._set_state("speaking", "")
        try:
            yield True
        finally:
            if task is not None:
                self._oot_tasks.discard(task)
            if self.state == "speaking":
                self._set_state("idle", "")

    def submit_text(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        self._user_activity("you typed")
        if self._elicitation_open() and self._resolve_elicitation_voice(text):
            self.emit("user", {"text": text, "partial": False})
            if self._turn is None or self._turn.done():
                self._set_state("idle", "")
            return

        async def go():
            async with self._ctl_lock:
                await self._cancel_turn()
                if self._listen_session or (self.listener is not None and self.state == "listening"):
                    self._abort_listen("")
                self._span_begin()
                self.emit("user", {"text": text, "partial": False})
                self._set_state("thinking", "Thinking")
                self._turn = asyncio.current_task()
                self._turn_was_tap = True
            await self._respond(text)
        asyncio.ensure_future(go())

    def action(self, key: str, payload: dict) -> None:
        async def go():
            try:
                if key in self.action_handlers:
                    await self.action_handlers[key](dict(payload))
                elif key == "navigate":
                    self.emit("caption", "Routing")
                    nav = await self.tools.build_nav(payload["name"], payload["lat"], payload["lon"],
                                                     payload.get("address", ""))
                    self.emit("nav", nav)
                    self.nav_open = True
                    self.emit("caption", "")
                elif key == "calendar":
                    path = self._write_ics(payload)
                    self.emit("toast", f"Added to calendar · {path.name}")
                    if not self.sim:
                        self.emit("open_file", path.as_uri())
            except Exception as e:                                   # noqa: BLE001
                log.exception("action failed")
                self.emit("caption", "")
                self.emit("toast", f"Couldn’t complete: {str(e)[:80]}")
        asyncio.ensure_future(go())

    def set_cabin_temp(self, delta: float) -> None:
        self.vehicle.cabin_temp_f = max(60, min(85, self.vehicle.cabin_temp_f + delta))
        self.emit("vehicle", self.vehicle.snapshot())

    def set_seat_heat(self) -> None:
        self.vehicle.seat_heat = (self.vehicle.seat_heat + 1) % 4
        self.emit("vehicle", self.vehicle.snapshot())

    # ── interruption ─────────────────────────────────────────────
    async def _cancel_turn(self) -> None:
        self._drop_hold()
        self.player.flush()
        for out in (self.room, self.sessions):
            if out is not None:
                out.clear_audio()
        if self.pipe_speaker is not None:
            await self.pipe_speaker.interrupt()
        self.emit("lips_stop", None)
        running = [t for t in (self._speaker, self._turn, *getattr(self, "_oot_tasks", ())) if t]
        for t in running:
            if not t.done() and t is not asyncio.current_task():
                t.cancel()
        for t in running:
            if not t.done() and t is not asyncio.current_task():
                try:
                    await t
                except (asyncio.CancelledError, Exception):          # noqa: BLE001
                    pass
        self._speaker = self._turn = None

    async def simulate_voice(self, text: str) -> None:
        """Play a request as if the driver spoke it: listening UI, live partials, mic level,
        endpoint pause — then the normal turn. Talking over a reply = barge-in."""
        if self.state in ("thinking", "speaking"):
            log.info("simulated barge-in")
            await self._cancel_turn()
        if self._listen_session:
            s, self._listen_session = self._listen_session, None
            await s.cancel()
        self._set_state("listening", "Listening")
        self.emit("user", {"text": "", "partial": True})
        self.emit("reply", "")
        rng = np.random.default_rng(abs(hash(text)) % 2**32)

        async def level_for(secs: float, voiced: bool) -> None:
            t = 0.0
            while t < secs:
                lv = (0.35 + 0.5 * rng.random() * abs(np.sin(time.monotonic() * 13))) if voiced else 0.04
                self.emit("level", float(lv))
                await asyncio.sleep(1 / 30)
                t += 1 / 30
        await level_for(0.55, False)
        words = text.split()
        for i, w in enumerate(words):
            self.emit("user", {"text": " ".join(words[:i + 1]), "partial": True})
            dur = (0.55 + 0.09 * len(w)) / 3.1 + (0.18 if w.endswith((",", ".")) else 0)
            await level_for(dur, True)
        await level_for(0.6, False)                              # endpoint silence
        self._span_begin()
        self.emit("user", {"text": text, "partial": False})
        self._set_state("thinking", "Thinking")
        self._turn = asyncio.create_task(self._respond(text))

    async def _barge_in(self, onset_t: float = 0.0) -> None:
        async with self._ctl_lock:
            if self.state not in ("thinking", "speaking"):
                return
            self._pending_reason = "interrupted"
            await self._cancel_turn()
            self._begin_listen(heard=True, onset_t=onset_t)

    async def _interrupt_to_idle(self, only_if_busy: bool = False) -> None:
        async with self._ctl_lock:
            if only_if_busy and self.state not in ("thinking", "speaking"):
                return
            self._pending_reason = "interrupted"
            await self._cancel_turn()
            self._set_state("idle", "")

    # ── reasoning + speech ───────────────────────────────────────
    def _route_line(self) -> str:
        """The active route, whoever started it: a flow or a card button starts one outside the model's history."""
        agent = getattr(getattr(self, "nav", None), "agent", None)
        dest = getattr(agent, "dest", None)
        if not getattr(agent, "active", False) or dest is None:
            return ""
        return (f"\nNavigation is active to {getattr(dest, 'name', '') or 'the destination'} right now; "
                "the guidance and the map are on screen.")

    def _order_line(self, now) -> str:
        """The live order status from the payment module (checkout, recent paid orders, app start)."""
        fn = getattr(getattr(self, "payment", None), "status_line", None)
        if not callable(fn):
            return ""
        try:
            line = fn(now)
        except Exception:                                            # noqa: BLE001
            log.exception("order status unavailable")
            return ""
        return ("\n" + line) if line else ""

    _RULES = (
        "Rules:\n"
        "- Your words are spoken aloud. Reply in 1–2 short sentences (max ~35 words). No lists, markdown, "
        "URLs or emoji. Say numbers the way a person would.\n"
        "- The screen shows rich cards from tools, so don't read every detail aloud; give the headline and the "
        "one thing that matters.\n"
        "- Use tools for anything about places, routes, charging, weather, current events or facts that may "
        "have changed. Never invent places, prices, hours or scores.\n"
        "- For anything about 'here', 'near me', 'my area' or local news, call web_search with local=true "
        "(news=true for news); to say where the car is, call get_current_location; for the date or time, "
        "call get_datetime.\n"
        "- For trips use plan_trip; for 'take me to'/'navigate' use navigate_to; for nearby things use "
        "find_places; for general questions use web_search.\n"
        "- Keep the driver safe: no long readouts, no video, no texting while driving.\n"
        "- The driver's words come from speech recognition and can be misheard. Ignore a garbled greeting "
        "at the start (the wake phrase, e.g. 'Hey, in homa' or 'Hello Swan'). When a name doesn't match "
        "anything but sounds like an item, place or option you just showed (e.g. 'Somersault' or "
        "'SummerShock' for samosa), ask 'Did you mean samosa?' instead of saying it isn't there.")

    def _persona(self) -> str:
        v = self.vehicle
        name = self.cfg.get("ASSISTANT_NAME", "Aria")
        return (f"You are {name}, the voice assistant built into a {v.name}. You are talking to the driver "
                f"({self.cfg.get('DRIVER_NAME', 'Driver')}) while they drive.\n")

    def _units(self) -> str:
        return "metric (km, °C)" if self.cfg.metric else "imperial (miles, °F)"

    def _state_line(self, now) -> str:
        """The clock, the car's position and its battery and cabin state."""
        v = self.vehicle
        return (
            f"Now: {now.strftime('%A %B %-d %Y, %-I:%M %p')}. Car location: "
            + (f"{v.place} ({v.lat:.4f},{v.lon:.4f}), from the GPS. "
               if v.fix_state in ("fix", "last") and getattr(v, "place_resolved", False)
               else f"GPS {v.lat:.4f},{v.lon:.4f}, city not looked up yet (call get_current_location). "
               if v.fix_state in ("fix", "last")
               else "unknown, no GPS position yet (call get_current_location; never assume a city). ") +
            (f"Fuel {v.fuel_pct:g}% ({v.fuel_range_km:g} km range). Battery {v.battery_pct:.0f}%." if v.gasoline
             else f"Battery {v.battery_pct:.0f}% (~{v.range_mi:.0f} mi range).") + f" Cabin {v.cabin_temp_f:.0f}°F.")

    def _speaker_line(self) -> str:
        return ("\n" + self.speaker.line()) if self.speaker is not None and self.speaker.line() else ""

    def _static_system(self) -> dict:
        """The system message with nothing in it that changes within a session."""
        power = " This car runs on gasoline. Use fuel for driving range. The battery level is separate." if self.vehicle.gasoline else ""
        return {"role": "system", "content": f"You are the in-car voice assistant.{power} Units: {self._units()}.\n{self._RULES}"}

    def _live_context(self, hint: str = "") -> str:
        """What the static system message leaves out: the moved lines, in their original order."""
        from .tools import local_now
        now = local_now(self.vehicle)
        vss = getattr(self, "vss", None)
        motion = vss.context_line() if hasattr(vss, "context_line") else ""
        state = (self._state_line(now)
                 .replace("Car location: unknown, no GPS position yet", "GPS unknown")
                 .replace("city not looked up yet (call get_current_location)", "city unknown (get_current_location)")
                 .replace("), from the GPS.", ") GPS.")
                 .replace(" mi range)", " mi)"))
        parts = [state, motion, *self.system_extra, self._route_line(), self._order_line(now),
                 self._speaker_line(), hint]
        return "\n".join(dict.fromkeys(p.strip() for p in parts if p and p.strip()))

    def _static_prefix(self) -> bool:
        return static_prefix_enabled(self.cfg)

    def _request_messages(self, hint: str = "") -> list[dict]:
        """The messages of one model request.

        With the static prefix the turn's live block is written into its user message by the first request and stays
        there, so the history is exactly what was sent and the next request extends this one. A hint that changes
        later in the turn (the tool-call nudge) goes after the history in this request only."""
        if self._static_prefix():
            if seal_live_context(self.messages, self._live_context(hint)):
                self._sealed_hint = hint
            return [self._static_system(), *self.messages, *hint_note(hint, self._sealed_hint)]
        return [self._system(hint), *self.messages]

    def _trim_history(self) -> None:
        """Keep the newest messages. With the static prefix the history may run half a window over before it is cut,
        so a trim breaks the request prefix once per half window instead of every turn."""
        cap = self.HISTORY * 4 if self.memory else self.HISTORY
        if self._static_prefix() and len(self.messages) <= cap + cap // 2:
            return
        self.messages = self.messages[-cap:]
        if self._static_prefix():
            self.fire_primer()

    def fire_primer(self) -> None:
        """Warm the daemon's cache with the static system message and tool list; never awaited by a turn."""
        prime = getattr(self.llm, "prime", None)
        if prime is None or not prime_enabled(self.cfg):
            return
        task = self._primer_task
        if task is not None and not task.done():
            task.cancel()
        self._primer_task = asyncio.ensure_future(self._prime(prime))

    async def _prime(self, prime) -> None:
        try:
            await prime([self._static_system()], stable_tool_order(self.tools.schemas))
        except asyncio.CancelledError:
            raise
        except Exception as e:                                       # noqa: BLE001
            log.debug("prompt primer failed: %s", e)

    def _system(self, hint: str = "") -> dict:
        if self._static_prefix():
            return self._static_system()
        from .tools import local_now
        now = local_now(self.vehicle)
        return {"role": "system", "content": (
            self._persona()
            + self._state_line(now) + f" Units: {self._units()}.\n"
            + self._RULES
            + "".join("\n" + line for line in self.system_extra)
            + self._route_line()
            + self._order_line(now)
            + self._speaker_line()
            + (("\n" + hint) if hint else ""))}

    async def _respond(self, user_text: str) -> None:
        was_tap = bool(self._turn_was_tap)
        self._turn_was_tap = False
        if not was_tap and self.cfg.flag("SPEAKER_GATE", False) and self.speaker is not None:
            task, self._speaker_task = self._speaker_task, None
            if task is not None and not task.done():
                try:
                    await asyncio.wait_for(asyncio.shield(task), 0.35)
                except Exception:                                    # noqa: BLE001
                    pass
            try:
                from .frontend.plugin import elicitation_open
                elicit = elicitation_open(self)
            except Exception:                                        # noqa: BLE001
                elicit = False
            score = getattr(self.speaker, "last_score", None)
            min_score = self.cfg.num("SPEAKER_GATE_MIN_SCORE", 0.0)
            rejected = score is not None and (
                (min_score > 0.0 and score < min_score)
                or (min_score <= 0.0 and self.speaker.tag == "passenger")
            )
            if not elicit and rejected:
                log.info("speaker_gate: dropped non-driver handsfree utterance score=%.2f tag=%s",
                         score, self.speaker.tag)
                self.emit("user", {"text": "", "partial": False})
                self._set_state("idle", "")
                return
        previous_control = getattr(self, "_last_voice_control", None)
        self._last_voice_control = None
        if await self._intercept(user_text):
            if self.state in ("thinking", "speaking", "listening"):
                self._set_state("idle", "")
            return
        if self.guard is not None:
            self.guard.begin_turn()
        self.messages.append({"role": "user", "content": neutralise_live_tags(user_text)})
        clip_tool_results(self.messages, int(self.cfg.num("TOOL_RESULT_KEEP_CHARS", TOOL_RESULT_KEEP_CHARS)))
        self._trim_history()
        while self.messages and self.messages[0]["role"] == "tool":       # never start on orphan tool msgs
            self.messages.pop(0)
        turn_idx = len(self.messages) - 1
        card_before = self.last_card
        if not self.llm:
            self.emit("toast", "No LLM configured — add a key to .env")
            self._set_state("idle", "")
            return
        self.filler.begin()
        self._llm_exc = None
        self._said_text = False
        if self._spans is None:
            self._span_begin()
        spans = self._spans
        question = getattr(self, "vehicle_clarification", lambda _: "")(user_text)
        commands = [] if question else getattr(self, "vehicle_commands", lambda _: [])(user_text)
        if not commands and not question and previous_control and time.monotonic() - previous_control[1] < 30:
            from .vehicle_dispatch import normalize
            follow = re.fullmatch(r"(?:now )?(?:turn|switch) (?:it|them) (on|off)", normalize(user_text))
            if follow:
                commands = [(previous_control[0], follow[1] == "on")]
        status = None if commands or question else getattr(self, "vehicle_status_request", lambda _: None)(user_text)
        mail = getattr(self, "mail_body_request", lambda _: None)(user_text)
        if mail or commands or question or status:
            self.emit("card", None)
            self._spoken = ""
            cancelled = False
            try:
                replies = [question] if question else []
                if mail:
                    from .google.foreground_tools import read_selected_body
                    try:
                        replies = [await read_selected_body(self, mail)]
                    except Exception:
                        replies = ["I couldn't read that body. Please open it again."]
                    commands, status = [], None
                if status:
                    from .vehicle_dispatch import status_reply
                    try:
                        result, _, _ = await self._timed_tool("vss_get_signals", {"domain": status[0]})
                        replies.append(status_reply(result, status[1]))
                    except Exception:
                        log.exception("vehicle status read failed")
                        replies.append("I could not verify the control state.")
                for action, value in commands:
                    try:
                        result, _, _ = await self._timed_tool("vss_set_feature", {"action": action, "value": value})
                    except Exception:
                        log.exception("vehicle command failed")
                        replies.append("I could not verify the control state.")
                        break
                    if result.get("error") or result.get("blocked") or "value" not in result:
                        replies.append(result.get("reason") or result.get("error") or "No readback.")
                        break
                    actual = result["value"]
                    if len(commands) == 1 and isinstance(actual, bool) and result.get("simulated"):
                        self._last_voice_control = action, time.monotonic()
                    label = ("on" if actual else "off") if isinstance(actual, bool) else str(actual)
                    if result.get("unit") == "%":
                        label += " percent"
                    elif result.get("unit") == "°C":
                        label += " degrees Celsius"
                    elif action.endswith("_recline"):
                        label += " degrees"
                    replies.append(f"{action.replace('_', ' ').capitalize()} {label}.")
                    if result.get("cleared_indicator") and " and " in user_text.casefold():
                        replies.append(result["cleared_indicator"].replace("_", " ").capitalize() + " off.")
                line = " ".join(replies)
                self.messages.append({"role": "assistant", "content": "Mail readback requested." if mail else line})
                self.emit("reply", line)
                q = asyncio.Queue()
                q.put_nowait(line)
                q.put_nowait(None)
                await self._speak_loop(q)
            except asyncio.CancelledError:
                cancelled = True
                raise
            finally:
                self._finish_turn(spans, turn_idx, card_before, cancelled)
            return
        planned = None
        if self._brain_ready():
            self.emit("card", None)
            planned = await self._plan_turn(user_text)
            plan, needs = planned
            log.info("brain_path=pipecat reason=%s", "tool" if needs else "chat")
            self.brain.sync_tools(user_text)
            await self.brain.run(turn_idx, card_before, spans, plan, needs, user_text)
            return
        self._spoken = ""
        self.short_tts.reset()
        self._speak_q = asyncio.Queue()
        self._speaker = asyncio.create_task(self._speak_loop(self._speak_q))
        shown = ""
        cancelled = False
        if planned is None:
            self.emit("card", None)
        hint = ""
        outcomes, subjects, t0, merged = [], {}, time.monotonic(), False
        metric = bool(getattr(self.cfg, "metric", False))
        plan, needs = planned if planned is not None else (await self._plan_only(user_text), None)
        compound = bool(plan and plan.kind == "compound")
        if compound:
            hint = COMPOUND_HINT
        if needs is None:
            needs = await self._needs_tool(user_text, plan)
        forced, nudged, self._cant = False, False, False
        self._turn_outcomes = outcomes
        self._cant_call = rules_call(user_text, tool_names(self.tools.schemas))
        self._vet_first = True
        try:
            if plan and plan.rule_actions:
                calls = [{"id": f"rule{i}", "name": a.name, "arguments": json.dumps(a.args)}
                         for i, a in enumerate(plan.rule_actions)]
                self.emit("caption", self.tools.captions.get(calls[0]["name"], "Working"))
                self._set_state("thinking")
                done, failed = [], []
                for c, (result, card, nav) in await self._run_tools(calls):
                    args = json.loads(c["arguments"])
                    result = label_stale(stamp(result))
                    outcomes.append(outcome_from(c["name"], args, result, metric))
                    if isinstance(result, dict) and result.get("error"):
                        failed.append(f"Tried {c['name']}({args}) and it failed: {result['error']}. Tell the driver.")
                        continue
                    self.planner.after(c["name"], args)
                    done.append(f"{c['name']} {args}")
                    if card:
                        self.last_card = card
                        self.emit("card", card)
                    if nav:
                        self.nav_open = True
                        self.emit("nav", nav)
                    if c["name"] == "set_climate":
                        self.emit("vehicle", self.vehicle.snapshot())
                lines = list(failed)
                if done:
                    lines.insert(0, "Already done this turn, do not call again: " + "; ".join(done)
                                 + ". Mention it briefly and handle the rest.")
                hint = "\n".join(([hint] if compound else []) + lines)
            confirmed = ""
            for _round in range(self.MAX_ROUNDS):
                buf = ""
                text_this_round = ""
                calls = None
                held = None
                if needs and not outcomes and not forced:
                    held = ""                                # hold text until we know a tool is called
                budget = self.cfg.num("TURN_BUDGET_S", 6)
                llm_t0, llm_first, usage = time.monotonic(), None, None
                try:
                    orch = getattr(self, "orchestrator", None)
                    if self._static_prefix():
                        turn_schemas = stable_tool_order(self.tools.schemas)
                    else:
                        turn_schemas = orch.select_tools(self.tools.schemas, user_text) if orch is not None else self.tools.schemas
                    async with asyncio.timeout(max(0.0, budget - (time.monotonic() - t0)) if compound else None):
                        replies = ReplyFilter()
                        async for ev in self.llm.stream(self._request_messages(hint), turn_schemas):
                            if ev[0] == "text":
                                chunk = replies.feed(ev[1])
                                if not chunk:
                                    continue
                                ev = ("text", chunk)
                            if ev[0] in ("text", "tool_calls"):
                                self._mark("first_token")
                                if llm_first is None:
                                    llm_first = time.monotonic() - llm_t0
                            if ev[0] == "usage":
                                usage = ev[1]
                            elif ev[0] == "text" and held is not None:
                                held += ev[1]
                                text_this_round += ev[1]
                            elif ev[0] == "text":
                                buf += ev[1]
                                text_this_round += ev[1]
                                shown = (shown + ev[1]) if shown else ev[1].lstrip()
                                self.emit("reply", clean_for_speech(shown))
                                buf = await self._flush_sentences(buf)
                            elif ev[0] == "tool_calls":
                                calls = ev[1]
                        tail = replies.finish(bool(calls))
                        if tail:
                            text_this_round += tail
                            if held is not None:
                                held += tail
                            else:
                                shown += tail
                                buf += tail
                                self.emit("reply", clean_for_speech(shown))
                except TimeoutError:
                    merged = True
                    await self._speak_merge(outcomes, subjects)
                    break
                except Exception as llm_err:                         # noqa: BLE001
                    self._llm_exc = llm_err                          # raised by the model call, not by a tool
                    raise
                finally:
                    self._record_llm(usage, llm_first, time.monotonic() - llm_t0)
                if nudged and NUDGE in hint:
                    hint = hint.replace(NUDGE, "").strip()
                if held is not None and not calls:
                    cant = cant_first(held)
                    if not nudged:
                        nudged, hint = True, (hint + "\n" + NUDGE).strip()
                        log.info("tool-call guarantee: no tool call for %r, nudging", user_text)
                        continue
                    forced = True
                    if self._cant_call:
                        log.info("tool-call guarantee: rules path %s", self._cant_call[0])
                        if cant or not held.strip():
                            await self._speak_q.put(LET_ME_TRY)
                        calls = [{"id": "rules-guarantee", "name": self._cant_call[0],
                                  "arguments": json.dumps(self._cant_call[1])}]
                        held, text_this_round = None, ""
                    else:
                        held = ASK_PLACE if cant or not held.strip() else held
                        text_this_round = held
                if held is not None:
                    shown = (shown + held) if shown else held.lstrip()
                    self.emit("reply", clean_for_speech(shown))
                    buf = await self._flush_sentences(held)
                if buf.strip() and not self._cant and self.short_tts.admit(buf, active_limit(self)):
                    await self._speak_q.put(buf)
                if self._cant and not calls and self._cant_call and not forced and not outcomes:
                    forced, self._cant = True, False
                    calls = [{"id": "rules-guarantee", "name": self._cant_call[0],
                              "arguments": json.dumps(self._cant_call[1])}]
                    text_this_round = LET_ME_TRY
                if not calls:
                    self.messages.append({"role": "assistant", "content": text_this_round})
                    if (compound or forced) and not self._spoken.strip() and not shown.strip():
                        merged = True
                        await self._speak_merge(outcomes, subjects)
                    break
                # tool round
                self.messages.append({"role": "assistant", "content": text_this_round or None, "tool_calls": [
                    {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}}
                    for c in calls]})
                self.emit("caption", self.tools.captions.get(calls[0]["name"], "Working"))
                if self.state != "speaking":
                    self._set_state("thinking")
                dup = [c for c in calls if self.planner and self._already_done(c)]
                todo = [c for c in calls if c not in dup]
                for c in dup:
                    self.messages.append({"role": "tool", "tool_call_id": c["id"], "content": tool_result_json(
                        {"ok": True, "already_done": True})})
                self._said_text = bool(shown.strip())
                confirmed = ""
                for c, (result, card, nav) in await self._run_tools(todo):
                    args = self._args(c)
                    result = label_stale(stamp(result))
                    if len(calls) == 1 and not compound and not shown.strip() and not outcomes:
                        from .brain.confirm import confirmation
                        confirmed = confirmation(c["name"], args, result, user_text)
                    subjects[c["name"]] = str(args.get("query") or args.get("category") or "")
                    outcomes.append(outcome_from(c["name"], args, result, metric))
                    if self.planner:
                        self.planner.after(c["name"], self._args(c))
                    self.messages.append({"role": "tool", "tool_call_id": c["id"], "content": tool_result_json(result)})
                    if card:
                        self.last_card = card
                        self.emit("card", card)
                    if nav:
                        self.nav_open = True
                        self.emit("nav", nav)
                    if c["name"] == "set_climate":
                        self.emit("vehicle", self.vehicle.snapshot())
                self._cant, self._vet_first = False, False
                if confirmed:
                    self.messages.append({"role": "assistant", "content": confirmed})
                    self.emit("reply", confirmed)
                    await self._speak_q.put(confirmed)
                    break
                if self.state == "thinking":
                    self.emit("caption", "Thinking")
                if shown:
                    shown += " "
                if compound and time.monotonic() - t0 > self.cfg.num("TURN_BUDGET_S", 6):
                    merged = True
                    await self._speak_merge(outcomes, subjects)
                    break
            else:
                if (compound or forced) and not merged and not shown.strip() and not self._spoken.strip():
                    merged = await self._speak_merge(outcomes, subjects)
            if not shown.strip() and not self._spoken.strip() and not self._said_text and not merged and not confirmed:
                line = ("I couldn't confirm the result. Please check before retrying." if outcomes
                        else "I didn't get a response. Please try again.")
                self.emit("reply", line)
                self.messages.append({"role": "assistant", "content": line})
                await self._speak_q.put(line)
            await self._speak_q.put(None)
            await self._speaker
        except asyncio.CancelledError:
            cancelled = True
            self._store_interrupted_note()
            raise
        except Exception as e:                                       # noqa: BLE001
            log.exception("turn failed")
            if e is self._llm_exc:
                self.llm_failed(e)
            if self._speaker and not self._speaker.done():
                self._speaker.cancel()
            self.emit("toast", f"{type(e).__name__}: {str(e)[:120]}")
            self.messages.append({"role": "assistant", "content": "(error)"})
        finally:
            self._finish_turn(spans, turn_idx, card_before, cancelled)

    def _store_interrupted_note(self) -> None:
        """Keep what was actually said so the model knows it was cut off."""
        said = self._spoken.strip()
        note = (said + " …(interrupted by the driver)") if said else "(interrupted by the driver)"
        last = self.messages[-1] if self.messages else {}
        if last.get("role") == "assistant" and not last.get("tool_calls"):
            last["content"] = note                         # replace the full reply with what was heard
        else:
            self.messages.append({"role": "assistant", "content": note})

    def _finish_turn(self, spans, turn_idx: int, card_before, cancelled: bool) -> None:
        self.filler.end()
        if self._barge is not None:
            self._drop_hold()
            self.player.resume()
        self._spans = None if self._spans is spans else self._spans
        self._mark_on(spans, "done")
        if self.memory:
            try:
                self.memory.record_turn(turn_idx, self.last_card if self.last_card is not card_before else None)
            except Exception:
                log.exception("could not record the turn")
        if not cancelled and self.state in ("thinking", "speaking"):
            self._set_state("idle", "")

    # ── Pipecat turn loop routing ────────────────────────────────
    def _brain_ready(self) -> bool:
        sp = self.pipe_speaker
        return self.brain is not None and sp is not None and sp.active and self.tts is not None

    async def _plan_only(self, user_text: str):
        try:
            return await self.planner.before(user_text) if self.planner else None
        except Exception:                                            # noqa: BLE001
            log.exception("planner failed")
            return None

    async def _plan_turn(self, user_text: str):
        plan = await self._plan_only(user_text)
        return plan, await self._needs_tool(user_text, plan)

    def _mark_on(self, spans, name: str) -> None:
        keep, self._spans = self._spans, spans
        try:
            self._mark(name)
        finally:
            self._spans = keep

    def _record_llm(self, usage: dict | None, first_s: float | None, total_s: float) -> None:
        u = usage or {}
        self._tel_call("llm", getattr(self.llm, "model", ""), getattr(self.llm, "provider", ""),
                       int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0),
                       float(u.get("cost") or 0.0), first_s, total_s)

    async def _speak_merge(self, outcomes: list, subjects: dict) -> bool:
        reply = merge_reply(outcomes, subjects)
        if reply:
            self.emit("reply", reply)
            self.messages.append({"role": "assistant", "content": reply})
            await self._speak_q.put(reply)
        return bool(reply)

    @staticmethod
    def _args(call: dict) -> dict:
        try:
            a = json.loads(call["arguments"] or "{}")
        except json.JSONDecodeError:
            return {}
        return a if isinstance(a, dict) else {}

    def _already_done(self, call: dict) -> bool:
        return self.planner.seen(call["name"], self._args(call))

    async def _needs_tool(self, text: str, plan) -> bool:
        if plan and plan.kind != "chat":
            return True
        try:
            return await needs_tool(text)
        except Exception:                                            # noqa: BLE001
            return False

    def _vet(self, sentence: str) -> str:
        """Replace a first-sentence 'can't do that' when no tool failed this turn; drop the rest of that reply."""
        out, self._cant, self._vet_first = vet_sentence(
            sentence, cant=self._cant, first=self._vet_first, outcomes=bool(self._turn_outcomes),
            cant_call=self._cant_call, seen=lambda call: bool(self.planner and self.planner.seen(*call)))
        return out

    async def _flush_sentences(self, buf: str) -> str:
        """Queue every complete sentence in buf (merging very short ones); return the rest."""
        sentences, rest = split_sentences(buf)
        for sentence in sentences:
            if (out := self._vet(sentence)) and self.short_tts.admit(out, active_limit(self)):
                await self._speak_q.put(out)
        return rest

    OUT_OF_TURN_WAIT_S = 30.0

    async def _speak_out_of_turn(self, q: asyncio.Queue) -> None:
        """Speech outside a turn (a payment line, a job follow-up, a nav cue, a retry prompt) on the Pipecat loop.

        Each utterance goes to the speaker pipeline as one ``TTSSpeakFrame`` and stays out of the model's history
        (the caller decides whether it is remembered). Utterances play one at a time in the order they were asked
        for, and one asked for while a turn is running waits for the turn to end, so it never lands between the
        turn's sentences. A barge-in drops it like any other speech."""
        from .pipeline.tool_handlers import IN_TURN
        sp = self.pipe_speaker
        if self._oot_lock is None:
            self._oot_lock = asyncio.Lock()
        in_turn = IN_TURN.get()
        async with (contextlib.nullcontext() if in_turn else self._oot_lock):     # the turn's own speech never queues behind others
            brain = self.brain
            if brain is not None and brain.running and not in_turn and not await brain.wait_free(self.OUT_OF_TURN_WAIT_S):
                log.warning("out-of-turn speech spoken over a turn that did not end in %.0fs", self.OUT_OF_TURN_WAIT_S)
            if not self._piped():                                    # the pipeline failed while this waited
                return await self._speak_loop_legacy(q)
            epoch = sp.interrupts
            pending: list[asyncio.Task] = []
            if not in_turn:                                          # inside a turn the turn's own level tasks stay
                self._level_tasks, self._silent_until = pending, 0.0
            try:
                while (sentence := await q.get()) is not None:
                    if text := clean_for_speech(sentence):
                        await sp.say(text)
                if in_turn:                                          # the turn's own sentence stays open until it returns
                    return
                await sp.wait_done()
                while sp.interrupts == epoch and (self.player.playing or any(not t.done() for t in pending)):
                    await asyncio.sleep(0.05)
            finally:
                if self._level_tasks is pending:
                    self._level_tasks = None
                for t in pending:
                    t.cancel()

    async def _speak_loop(self, q: asyncio.Queue) -> None:
        """Speak what the queue holds, until it yields None. Outside a turn on the Pipecat loop it is queued behind the turn."""
        if getattr(self, "brain", None) is not None and self._brain_ready():
            return await self._speak_out_of_turn(q)
        await self._speak_loop_legacy(q)

    async def _speak_loop_legacy(self, q: asyncio.Queue) -> None:
        """Synthesise sentences in order; synthesis of N+1 overlaps playback of N."""
        pending: list[asyncio.Task] = []
        silent_until = 0.0
        self._level_tasks, self._silent_until = pending, 0.0
        try:
            while True:
                sentence = await q.get()
                if sentence is None:
                    break
                text = clean_for_speech(sentence)
                if not text:
                    continue
                if self._piped():
                    await self.pipe_speaker.say(text)
                    continue
                stream = self._synth_stream(text)
                if stream is not None:
                    start = await self._speak_stream(stream, text, pending)
                    silent_until = max(silent_until, start)
                    continue
                speech = await self._synth(text)
                self._mark("tts_first_chunk")
                if speech.pcm16:
                    start = self.player.enqueue(speech.pcm16, final=True)
                    self._mark("first_audio", at=start)
                else:
                    start = max(time.monotonic(), silent_until)
                    silent_until = start + speech.duration
                if self.state != "speaking":
                    self._set_state("speaking", "")
                self._spoken += " " + text
                self.emit("words", [(w, start + s, d) for w, s, d in speech.words])
                pending = [t for t in pending if not t.done()]
                pending.append(asyncio.ensure_future(self._level_until(start, start + speech.duration)))
            # drain
            if self.pipe_speaker is not None and self.pipe_speaker.active:
                await self.pipe_speaker.wait_done()
            while self.player.playing or any(not t.done() for t in pending):
                await asyncio.sleep(0.05)
        finally:
            piped, self._level_tasks = self._level_tasks or [], None
            for t in [*pending, *piped]:
                t.cancel()

    def _synth_stream(self, text: str):
        fn = getattr(self.tts, "synth_stream", None) if self.tts else None
        return fn(text) if fn else None

    async def _speak_stream(self, stream, text: str, pending: list) -> float:
        """Enqueue chunks as they are generated; returns the playback end time of the sentence."""
        end = 0.0
        first = True
        try:
            async for chunk in stream:
                self._mark("tts_first_chunk")
                if chunk.pcm16:
                    start = self.player.enqueue(chunk.pcm16)
                    self._mark("first_audio", at=start)
                else:
                    start = end
                end = start + chunk.duration
                if first:
                    first = False
                    if self.state != "speaking":
                        self._set_state("speaking", "")
                    self._spoken += " " + text
                self.emit("words", [(w, start + s, d) for w, s, d in chunk.words])
                pending[:] = [t for t in pending if not t.done()]
                if chunk.pcm16:
                    pending.append(asyncio.ensure_future(self._level_until(start, end)))
        except Exception as e:                                       # noqa: BLE001
            if not first:
                log.warning("tts stream failed: %s", e)
                return end
            log.warning("tts failed: %s", e)
            self.emit("toast", f"Voice unavailable: {str(e)[:60]}")
            self.tts = None
            dur = max(0.8, len(text.split()) / 2.7)
            start = time.monotonic()
            self._set_state("speaking", "")
            self._spoken += " " + text
            sp = _SilentSpeech(text, dur)
            self.emit("words", [(w, start + s, d) for w, s, d in sp.words])
            pending.append(asyncio.ensure_future(self._level_until(start, start + dur)))
            return start + dur
        finally:
            self._release_player()
            aclose = getattr(stream, "aclose", None)
            if aclose:
                await aclose()
        return end

    async def _synth(self, text: str) -> Speech:
        if self.tts:
            try:
                return await self.tts.synth(text)
            except Exception as e:                                   # noqa: BLE001
                log.warning("tts failed: %s", e)
                self.emit("toast", f"Voice unavailable: {str(e)[:60]}")
                self.tts = None
        # silent speech: the avatar still talks at a natural pace
        dur = max(0.8, len(text.split()) / 2.7)
        return _SilentSpeech(text, dur)

    async def _level_until(self, start: float, end: float) -> None:
        """Publish the playback envelope (or a synthetic one for silent speech)."""
        await asyncio.sleep(max(0.0, start - time.monotonic()))
        t0 = time.monotonic()
        while time.monotonic() < end:
            if self.player.playing:
                lv = float(np.clip((self.player.level_db + 50) / 38, 0, 1))
            else:
                t = time.monotonic() - t0
                lv = 0.35 + 0.35 * abs(np.sin(t * 2 * np.pi * 2.3))
            self.emit("level", lv)
            await asyncio.sleep(1 / 30)

    def _write_ics(self, p: dict) -> Path:
        start = dt.datetime.now().replace(second=0, microsecond=0) + dt.timedelta(minutes=30)
        end = start + dt.timedelta(seconds=float(p.get("duration_s", 3600)))
        f = lambda t: t.strftime("%Y%m%dT%H%M%S")
        out = Path.home() / "Downloads"
        out = out if (out.exists() and not self.sim) else self.cache
        path = out / f"{re.sub(r'[^A-Za-z0-9]+', '_', p.get('title', 'trip'))[:40]}.ics"
        path.write_text("\r\n".join([
            "BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Elevatics//Cabin Assistant//EN", "BEGIN:VEVENT",
            f"UID:{int(time.time())}@cabin", f"DTSTAMP:{f(dt.datetime.now())}", f"DTSTART:{f(start)}",
            f"DTEND:{f(end)}", f"SUMMARY:{p.get('title', 'Trip')}", f"LOCATION:{p.get('location', '')}",
            f"DESCRIPTION:{p.get('when', '')}", "END:VEVENT", "END:VCALENDAR", ""]))
        return path


class BargeHold:
    """Speech over the reply while it is paused, waiting for its transcript."""

    def __init__(self, remote: bool, onset_t: float, session=None) -> None:
        self.remote, self.onset_t, self.session = remote, onset_t, session
        self.started = time.monotonic()
        self.stopped: float | None = None        # when the speech ended; the verification timeout counts from here
        self.timer: asyncio.Task | None = None
        self.paused_at_s = 0.0                   # playback position when it paused
        self.finishing = False                   # engine-side recognition: the speech ended, the text is on its way


class _SilentSpeech(Speech):
    def __init__(self, text: str, dur: float) -> None:
        super().__init__(b"", estimate_words(text, dur))
        self._dur = dur

    @property
    def duration(self) -> float:
        return self._dur
