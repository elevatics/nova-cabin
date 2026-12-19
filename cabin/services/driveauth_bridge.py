"""Chooses the payment verifier: DriveOS's real voice/face ladder, or its simulated one.

Both are driven through the same ``verify(timeout) -> AuthResult`` surface and the same DriveAuth decision
engine (voice, then face, then a one-time code). The simulated verifier exists only when the app was started
with ``--sim``. Otherwise a missing or broken verifier means no verification: the checkout is refused, and the
build is retried at the next checkout.
"""
from __future__ import annotations

import asyncio
import collections
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from .. import audio
from ..peripherals.client import PeripheralClient, PeripheralConfig

log = logging.getLogger("payment.bridge")

OUTCOMES = ("accept", "impostor", "spoof", "unavailable")
RETRY_S = 3.0


class MicRing:
    """The engine microphone as DriveOS reads it: ``seq`` frames pushed so far, ``frames_since(seq)`` as
    ``(seq, pcm16 bytes, None)`` (16 kHz mono). Fed from ``audio.frame_listeners``; the audio thread only appends."""

    device_name = ""

    def __init__(self, seconds: float = 8.0):
        self.seq = 0
        self._ring: collections.deque = collections.deque(maxlen=max(1, int(seconds * 1000 / audio.FRAME_MS)))
        self._lock = threading.Lock()

    def push(self, frame: np.ndarray) -> None:
        with self._lock:
            self._ring.append((self.seq, np.array(frame, dtype=np.float32, copy=True)))
            self.seq += 1

    def frames_since(self, seq: int) -> list[tuple[int, bytes, bytes | None]]:
        with self._lock:
            items = [it for it in self._ring if it[0] >= seq]
        return [(n, (np.clip(x, -1.0, 1.0) * 32767).astype(np.int16).tobytes(), None) for n, x in items]

    def last_seconds(self, seconds: float) -> np.ndarray:
        n = max(1, int(seconds * 1000 / audio.FRAME_MS))
        with self._lock:
            items = list(self._ring)[-n:]
        return np.concatenate([x for _, x in items]) if items else np.zeros(0, dtype=np.float32)

    def attach(self) -> None:
        if self.push not in audio.frame_listeners:
            audio.frame_listeners.append(self.push)

    def detach(self) -> None:
        if self.push in audio.frame_listeners:
            audio.frame_listeners.remove(self.push)


class _SessionTranscriber:
    """Adapts the engine's session-style STT to DriveOS's ``transcribe(pcm16, vocabulary=)``."""

    def __init__(self, get_stt: Callable[[], Any]):
        self._get = get_stt

    async def transcribe(self, pcm16: bytes, *, vocabulary: str = "") -> str:
        stt = self._get()
        if stt is None:
            return ""
        s = stt.session(None)
        await s.feed(pcm16)
        return await s.finish()


@dataclass
class RemoteAuthResult:
    """Result compatible with ``AuthResult`` returned by ``RemoteFaceVerifier``."""

    tier: Any
    method: str
    success: bool
    detail: str = ""
    outcome: str = "impostor"
    driver_id: str | None = None
    confidence: float = 0.0
    reason: str = ""


@dataclass(frozen=True)
class RemoteFaceScan:
    """Synchronous F455 scan result matching ``driveos.biometrics.f455`` for ``presence``."""

    matched: bool
    user_id: str | None
    spoof_detected: bool
    available: bool
    status: str = ""
    confidence: float = 0.0
    reason: str = ""


class RemoteFaceClient:
    """F455 RPC client forwarding status & auth checks to ``nova peripheral-daemon``."""

    def __init__(self, client: PeripheralClient, *, sync_client: Any = None) -> None:
        self.client = client
        self._sync_client = sync_client
        self.hub = None  # the preview hub lives in the daemon process; frames come from its preview endpoint

    def _sync_request(self, method: str, path: str, body: dict[str, Any] | None, timeout_s: float) -> dict[str, Any]:
        """One blocking call to the daemon; raises on any transport or HTTP failure."""
        url = f"{self.client.base_url}{path}"
        headers = self.client.auth_headers()
        kwargs: dict[str, Any] = {"headers": headers, "timeout": timeout_s}
        if body is not None:
            kwargs["json"] = body
        if self._sync_client is not None:
            resp = self._sync_client.request(method, url, **kwargs)
        else:
            resp = httpx.request(method, url, verify=self.client.tls_ca or True, **kwargs)
        resp.raise_for_status()
        return resp.json() if resp.content else {}

    def device_present(self) -> bool:
        try:
            return bool(self._sync_request("GET", "/api/faceid/status", None, 5.0).get("available"))
        except Exception as exc:  # noqa: BLE001
            log.debug("remote F455 presence probe failed: %s", exc)
            return False

    def list_users(self) -> list[str]:
        try:
            return [str(u) for u in self._sync_request("GET", "/api/faceid/users", None, 5.0).get("users") or []]
        except Exception as exc:  # noqa: BLE001
            log.debug("remote F455 list failed: %s", exc)
            return []

    def remove_user(self, user_id: str) -> bool:
        try:
            return bool(self._sync_request("POST", "/api/faceid/remove", {"user_id": user_id}, 5.0).get("removed"))
        except Exception as exc:  # noqa: BLE001
            log.debug("remote F455 remove failed: %s", exc)
            return False

    def cancel(self) -> None:
        try:
            self._sync_request("POST", "/api/faceid/cancel", None, 5.0)
        except Exception as exc:  # noqa: BLE001
            log.debug("remote F455 cancel failed: %s", exc)

    def enroll(self, user_id: str, timeout_s: float = 30.0) -> Any:
        """Enroll on the camera; an F455Result, unavailable rather than raising when the daemon is unreachable."""
        from driveos.biometrics.f455 import F455Result

        try:
            res = self._sync_request("POST", "/api/faceid/enroll",
                                     {"user_id": user_id, "timeout_s": timeout_s}, float(timeout_s) + 5.0)
        except Exception as exc:  # noqa: BLE001
            log.debug("remote F455 enroll failed: %s", exc)
            return F455Result(status="Unavailable", available=False)
        matched = bool(res.get("matched"))
        uid = res.get("user_id")
        return F455Result(
            matched=matched,
            user_id=str(uid) if (matched and uid is not None) else None,
            spoof_detected=bool(res.get("spoof_detected")),
            status=str(res.get("status") or ("Success" if matched else "Unavailable")),
            available=bool(res.get("available", True)),
            latency_ms=float(res.get("latency_ms") or 0.0),
        )

    async def status(self) -> dict[str, Any]:
        return await self.client.faceid_status()

    async def authenticate_async(self, timeout_s: float = 5.0) -> dict[str, Any]:
        return await self.client.faceid_authenticate(timeout_s=timeout_s)

    def authenticate(self, timeout_s: float = 5.0) -> RemoteFaceScan:
        """Synchronous RPC used via ``asyncio.to_thread`` by ``F455Identity.check``."""
        url = f"{self.client.base_url}/api/faceid/authenticate"
        headers = self.client.auth_headers()
        req_timeout = max(5.0, float(timeout_s) + 2.0)
        try:
            if self._sync_client is not None:
                resp = self._sync_client.post(url, headers=headers, json={"timeout_s": timeout_s}, timeout=req_timeout)
            else:
                verify: str | bool = self.client.tls_ca or True
                resp = httpx.post(url, headers=headers, json={"timeout_s": timeout_s}, verify=verify, timeout=req_timeout)
            resp.raise_for_status()
            res = resp.json() if resp.content else {}
        except Exception as exc:  # noqa: BLE001
            log.debug("remote F455 sync authenticate failed: %s", exc)
            return self._unavailable(exc)
        return self._scan_from(res)

    @staticmethod
    def _scan_from(res: dict[str, Any]) -> RemoteFaceScan:
        auth_ok = bool(res.get("authenticated"))
        spoof = bool(res.get("spoof_detected"))
        reason = str(res.get("reason") or ("matched" if auth_ok else "not_matched"))
        status_word = str(res.get("status") or ("Success" if auth_ok else ("Unavailable" if "unavailable" in reason else "Timeout")))
        avail = bool(res.get("available", "unavailable" not in reason.lower()))
        uid = res.get("driver_id")
        return RemoteFaceScan(
            matched=auth_ok and not spoof,
            user_id=str(uid) if (auth_ok and uid is not None) else None,
            spoof_detected=spoof,
            available=avail,
            status=status_word,
            confidence=float(res.get("confidence") or 0.0),
            reason=reason,
        )

    @staticmethod
    def _unavailable(exc: Exception) -> RemoteFaceScan:
        return RemoteFaceScan(matched=False, user_id=None, spoof_detected=False, available=False,
                              status="Unavailable", reason=type(exc).__name__)

    async def scan_async(self, timeout_s: float = 5.0) -> RemoteFaceScan:
        """The same scan over the peripheral client's async path (its injected http client and settings)."""
        try:
            res = await self.authenticate_async(timeout_s)
        except Exception as exc:  # noqa: BLE001
            log.debug("remote F455 async authenticate failed: %s", exc)
            return self._unavailable(exc)
        return self._scan_from(res or {})


class RemoteFaceRung:
    """The rung-shaped state the phone-change gate steers: the client, the last scan and an expected-user hook.

    ``_expected`` is None until a caller installs one; installed, it names the only user whose face is accepted
    (a result of None then refuses every face), the same contract as the on-device F455 rung."""

    def __init__(self, client: RemoteFaceClient) -> None:
        self.client = client
        self.last: RemoteFaceScan | None = None
        self._expected: Callable[[], str | None] | None = None


class RemoteFaceVerifier:
    """Face-ID verifier backed by ``RemoteFaceClient`` (biometric templates stay on Pi F455)."""

    def __init__(self, face_client: RemoteFaceClient) -> None:
        self.client = face_client
        self.rung = RemoteFaceRung(face_client)
        self.available = True
        self._host: Any = None

    def bind(self, host: Any) -> None:
        self._host = host

    async def verify(self, timeout_s: float = 5.0) -> RemoteAuthResult:
        try:
            scan = await self.client.scan_async(timeout_s)
        except Exception as exc:  # noqa: BLE001
            log.warning("remote F455 authenticate failed: %s", exc)
            return RemoteAuthResult(
                tier="biometric",
                method="face",
                success=False,
                detail="Remote Face ID unavailable",
                outcome="unavailable",
                reason=type(exc).__name__,
            )
        rung = self.rung
        accepted = bool(scan.matched)
        reason = scan.reason or ("matched" if accepted else "not_matched")
        detail = "" if accepted else reason
        if rung._expected is not None and accepted and scan.user_id != rung._expected():
            accepted, reason, detail = False, "other_user", "That face doesn't belong to this profile."
            scan = replace(scan, matched=False, status="OtherUser")
        rung.last = scan
        outcome = "accept" if accepted else ("unavailable" if (not scan.available or "unavailable" in reason) else "impostor")
        try:
            from driveos.biometrics.models import AuthTier

            tier: Any = AuthTier.BIOMETRIC
        except Exception:  # noqa: BLE001
            tier = "biometric"
        return RemoteAuthResult(
            tier=tier,
            method="face",
            success=accepted,
            detail=detail,
            outcome=outcome,
            driver_id=scan.user_id if accepted else None,
            confidence=scan.confidence,
            reason=reason,
        )


class VerifierBridge:
    def __init__(self, home: Path, *, simulated: bool, sim_voice: str = "accept", sim_face: str = "accept",
                 step_s: float = 0.9, stt: Callable[[], Any] | None = None,
                 cfg=None, peripheral_client: PeripheralClient | None = None):
        self.home = home
        self._simulated_initial = simulated
        self.simulated = simulated
        self._get_stt = stt
        self.cfg = cfg
        self._peripheral = peripheral_client
        self.ring: MicRing | None = None
        self.sim_voice = sim_voice if sim_voice in OUTCOMES else "accept"
        self.sim_face = sim_face if sim_face in OUTCOMES else "accept"
        self.step_s = step_s
        self._sim: Any = None
        self._voice: Any = None
        self._face: Any = None
        self._built = False
        self._retry_at = 0.0
        self.unavailable_reason = ""
        self._build_lock = threading.RLock()

    def reset(self) -> None:
        """Forget the verifiers built so far; the next ``verifier_for`` rebuilds them (after an enrollment)."""
        if self.ring is not None:
            self.ring.detach()
            self.ring = None
        self._built = False
        self._retry_at = 0.0
        self._voice = self._face = self._sim = None
        self.unavailable_reason = ""
        self.simulated = self._simulated_initial

    # construction ------------------------------------------------------------
    def _config(self):
        from driveos.config import BiometricsConfig
        return BiometricsConfig(home=self.home / "driveos", sim_voice=self.sim_voice, sim_face=self.sim_face)

    def _build(self) -> None:
        with self._build_lock:
            self._build_once()

    def _build_once(self) -> None:
        if self._built:
            return
        now = time.monotonic()
        if now < self._retry_at:
            return
        self._built = True
        if self.simulated:
            from driveos.biometrics.sim import SimulatedVoiceFirstVerifier
            self._sim = SimulatedVoiceFirstVerifier(self._config(), step_s=self.step_s)
            return
        cfg = self._config()
        why = ""
        try:
            from driveos.biometrics.factory import (
                build_face_first,
                build_voice_first,
            )
            voice, why = build_voice_first(cfg, require_enrollment=True)
            if voice is not None:
                self.ring = MicRing()
                self.ring.attach()
                voice.attach_audio(self.ring, _SessionTranscriber(self._get_stt or (lambda: None)))
            face = None
            if self._peripheral is not None or (
                self.cfg is not None and PeripheralConfig.from_settings(self.cfg).use_remote_faceid()
            ):
                pc = self._peripheral or PeripheralClient.from_settings(self.cfg)
                face = RemoteFaceVerifier(RemoteFaceClient(pc)) if pc is not None else None
            elif voice is not None:
                from driveos.biometrics.verifier import FaceFirstVerifier
                face = FaceFirstVerifier.sharing(voice)
            else:
                face = build_face_first(cfg)
            self._voice, self._face = voice, face
        except Exception as e:                                       # noqa: BLE001
            self._voice = self._face = None
            why = repr(e)
            if self._peripheral is not None or (
                self.cfg is not None and PeripheralConfig.from_settings(self.cfg).use_remote_faceid()
            ):
                pc = self._peripheral or PeripheralClient.from_settings(self.cfg)
                if pc is not None:
                    self._face = RemoteFaceVerifier(RemoteFaceClient(pc))
                    why = ""
        if self._voice is None and self.ring is not None:
            self.ring.detach()
            self.ring = None
        if self._voice is None and self._face is None:
            reason = str(why or "no voice enrollment and no face camera")
            if reason != self.unavailable_reason:
                log.warning("no usable voice or camera verifier (%s); checkouts are refused until one is "
                            "available", reason)
            self.unavailable_reason = reason
            self._built = False                                      # retry at the next checkout
            self._retry_at = time.monotonic() + RETRY_S              # but not on every card redraw
        else:
            self.unavailable_reason = ""

    @property
    def unavailable(self) -> bool:
        """True when no verifier of either kind can run (never true under ``--sim``)."""
        self._build()
        return not self.simulated and self._voice is None and self._face is None

    def real_methods(self) -> list[str]:
        """Which real verifiers exist ("Voice ID", "Face ID"); builds them on first call."""
        self._build()
        if self.simulated:
            return []
        return [n for n, v in (("Voice ID", self._voice), ("Face ID", self._face)) if v is not None]

    def face_client(self) -> Any | None:
        """The F455 client behind the face rung (built on first use), or None when there is no real camera.
        It serialises scans itself: a second scan while one runs reports ``Busy``."""
        self._build()
        if self.simulated:
            return None
        if isinstance(self._face, RemoteFaceVerifier):
            return self._face.client
        return getattr(getattr(self._face, "rung", None), "client", None)

    # use ---------------------------------------------------------------------
    def verifier_for(self, method: str, host) -> Any | None:
        """The verifier for ``voice`` or ``face``; None when that modality is not available on this device."""
        self._build()
        if self.simulated:
            sim = self._sim
            sim.bind(host)
            if method == "face":
                sim.set_outcome("voice", "unavailable")
            else:
                sim.set_outcome("voice", self.sim_voice)
            sim.set_outcome("face", self.sim_face)
            return sim
        if method == "face":
            if self._face is None:
                self._built = False
                self._retry_at = 0.0
                self._build()
            elif not getattr(self._face, "available", True):
                client = getattr(getattr(self._face, "rung", None), "client", None)
                if client is not None and hasattr(client, "_present"):
                    client._present = None
                if not getattr(self._face, "available", True):
                    log.info("face rung unavailable; rebuilding verifier")
                    self._built = False
                    self._retry_at = 0.0
                    self._build()
        chosen = self._voice if method == "voice" else self._face
        if chosen is not None:
            chosen.bind(host)
        return chosen

