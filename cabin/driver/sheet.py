"""Driver sheet controller. QML sends driver_* actions; this emits the driver map."""
from __future__ import annotations

import logging
import re
from pathlib import Path

from driveos.biometrics.enroll import ConsentRequired
from driveos.server.enroll import EnrollError

from ..config import ROOT
from ..wallet import Wallet, data_dir
from .connections import ConnectionsTab
from .consent import ConsentStore
from .face_enroll import FaceEnroll
from .google_tab import GoogleRow
from .memory_tab import MemoryTab
from .paths import biometrics_config, biometrics_home
from .phone_change import PhoneChange
from .profiles import Profiles
from .voice_enroll import VoiceEnroll

log = logging.getLogger("driver.sheet")

TABS = ("face", "voice", "models", "cards", "memory", "profile", "apps")
EXPECTED = (ConsentRequired, EnrollError, ValueError)


class DriverSheet:
    def __init__(self, engine, *, wallet: Wallet | None = None, voice=None, face=None, memory=None,
                 home: Path | None = None, profiles: Profiles | None = None, face_user=None, face_lookup=None, otp_factory=None):
        self.engine = engine
        self.open = False
        self.tab = "profile"
        self.notice = ""
        self.pending: dict | None = None
        self.home = Path(home) if home is not None else biometrics_home(engine)
        self.consent = ConsentStore(self.home)
        self.wallet = wallet or _wallet(engine)
        self.voice = voice or VoiceEnroll(engine, home=self.home, consent=self.consent, on_change=self._changed,
                                          on_enrolled=self._enrolled)
        self.face = face or FaceEnroll(engine, home=self.home, consent=self.consent, on_change=self._changed,
                                       voice_active=lambda: self.voice.state().get("busy", False))
        self.memory = memory or MemoryTab(engine)
        self.connections = ConnectionsTab(engine, on_change=self._changed)
        self._face_lookup = face_lookup or self._face_lookup_default
        self._face_user = face_user or self._face_user_default
        self.profiles = profiles if profiles is not None else _profiles(engine)
        self.google = GoogleRow(engine, self._changed)
        self.change = PhoneChange(engine, self.profiles, face_user=self._face_user,
                                  face_lookup=self._face_lookup,
                                  face_ids=lambda: [str(f.get("id") or "") for f in self.face.state().get("profiles", [])],
                                  face_delete=lambda fid: self.face.delete(fid), otp_factory=otp_factory or self._otp_factory, on_change=self._changed,
                                  on_notice=self._set_notice) if self.profiles is not None else None
        engine.action_handlers.update({
            "driver_open": self._open, "driver_close": self._close, "driver_tab": self._tab,
            "driver_consent": self._consent, "driver_confirm": self._confirm, "driver_cancel": self._cancel,
            "driver_voice_start": self._voice_start, "driver_voice_cancel": self._voice_cancel, "driver_voice_take": self._voice_take,
            "driver_voice_rename": self._voice_rename, "driver_voice_delete": self._voice_delete,
            "driver_face_start": self._face_start, "driver_face_select": self._face_select,
            "driver_face_rename": self._face_rename, "driver_face_delete": self._face_delete,
            "driver_face_dismiss": self._face_dismiss,
            "driver_card_add": self._card_add, "driver_card_edit": self._card_edit,
            "driver_card_remove": self._card_remove, "driver_card_default": self._card_default,
            "driver_profile_save": self._profile_save, "driver_profile_make_driver": self._profile_make_driver,
            "driver_profile_remove": self._profile_remove,
            "driver_profile_link_face": self._profile_link_face,
            "driver_profile_unlink_face": self._profile_unlink_face, "driver_phone_submit": self._phone_submit,
            "driver_phone_code": self._phone_code, "driver_phone_cancel": self._phone_cancel,
            "driver_memory_forget": self._forget, "driver_memory_forget_all": self._forget_all,
            "driver_model_select": self._model_select,
            **self.google.handlers(),
            **self.connections.handlers(),
        })

    # state -------------------------------------------------------------------
    def snapshot(self) -> dict:
        face = self.face.state()
        pending = self.pending
        if pending is None and face.get("link"):
            pending = {"kind": "face_link", "text": face.get("message") or "Link this face?"}
        return {"open": self.open, "tab": self.tab, "state": {
            "profile": self._profile_state(face), "voice": self.voice.state(), "face": face,
            "cards": self.wallet.public() if self.wallet is not None else [],
            "memory": self.memory.snapshot(), "models": self._models_state(),
            "connections": self.connections.state(),
            "consent": self.consent.all(), "pending": pending,
            "notice": self.notice}}

    def _profile_state(self, face: dict | None = None) -> dict:
        if self.profiles is None:
            return {"items": [], "faces": [], "change": {"stage": "idle"}, "confirm_sms": True}
        face = face if face is not None else self.face.state()
        faces = [{"id": str(f.get("id") or ""), "name": str(f.get("name") or "")}
                 for f in (face.get("profiles") or []) if f.get("id")]
        names = {f["id"]: f["name"] for f in faces}
        face_user = self._face_user
        items = [{k: p[k] for k in ("id", "name", "role", "phone_last4", "phone_masked", "face_id")}
                 | {"google": self.google.state(p["id"]), "face_linked": bool(face_user(p["id"])), "face_name": names.get(p["face_id"], ""),
                    "face_missing": bool(p["face_id"]) and not face_user(p["id"])}
                 for p in self.profiles.all()]
        cfg = getattr(self.engine, "cfg", None)
        return {"items": items, "faces": faces, "change": self.change.state(),
                "confirm_sms": cfg.flag("PHONE_CONFIRM_SMS", True) if cfg is not None else True}

    def _face_user_default(self, profile_id: str) -> str | None:
        """The camera user id of the face linked to this person profile, or None."""
        item = next((p for p in self.profiles.all() if p["id"] == profile_id), None) if self.profiles else None
        return self._face_lookup(item["face_id"]) if item and item.get("face_id") else None

    def greeting_name(self, uid: str) -> str:
        """Resolve a unique enrollment locally, without linking an account."""
        from driveos.biometrics.f455 import FaceUserMap
        users = FaceUserMap(biometrics_config(self.home).home)
        matches = [p for p in users.profiles() if users.get(p["id"]) == uid]
        if len(matches) != 1 or matches[0].get("role") != "driver":
            return ""
        return str(matches[0].get("name") or "").strip()

    def _face_lookup_default(self, face_id: str) -> str | None:
        """The camera user id enrolled under this face-tab profile, or None."""
        from driveos.biometrics.f455 import FaceUserMap
        try:
            return FaceUserMap(biometrics_config(self.home).home).get(face_id)
        except (ValueError, OSError):
            return None

    def _otp_factory(self):
        """A code service for a number being added: Twilio Verify, or the simulated one only under ``--sim``."""
        from ..flows.adapters import VerifyOtpService, build_verify
        verify = build_verify(self.engine.cfg, need_phone=False)
        if verify is not None:
            return VerifyOtpService(verify, max_attempts=3)
        if getattr(self.engine, "explicit_sim", False):
            return getattr(getattr(self.engine, "payment", None), "otp", None)
        return None

    def _set_notice(self, text: str) -> None:
        self.notice = text

    def _publish(self) -> None:
        self.engine.emit("driver", self.snapshot())

    def _changed(self) -> None:
        if self.open:
            self._publish()

    def _enrolled(self) -> None:
        bridge = getattr(getattr(self.engine, "payment", None), "bridge", None)
        reset = getattr(bridge, "reset", None)
        if callable(reset):
            reset()

    async def _refresh(self) -> None:
        parts = [self.voice, self.face, self.memory]
        if self.tab == "models":
            parts.append(self.connections)
        for part in parts:
            try:
                await part.refresh()
            except Exception:
                log.exception("driver sheet refresh failed")

    async def _guard(self, coro) -> None:
        """Run an action; a refused or invalid request becomes the sheet's notice instead of a crash."""
        try:
            await coro
        except EXPECTED as e:
            self.notice = str(e) or type(e).__name__
        self._publish()

    # open / tabs -------------------------------------------------------------
    async def _open(self, _payload: dict) -> None:
        self.open = True
        self.notice = ""
        self._publish()
        await self._refresh()
        self._publish()

    async def _stop_voice_take(self) -> None:
        """Closing the sheet or leaving the voice tab must release the mic."""
        try:
            stage = str((self.voice.state() or {}).get("stage") or "")
        except Exception:
            log.exception("voice state unreadable")
            return
        if stage not in ("recording", "analyzing"):
            return
        try:
            await self.voice.cancel()
        except Exception:
            log.exception("could not cancel the voice take")

    async def _close(self, _payload: dict) -> None:
        await self._stop_voice_take()
        self.open = False
        self.pending = None
        self._publish()

    def _models_state(self) -> dict:
        """What the Models page shows. Speech recognition and the wake word are display only."""
        cfg = getattr(self.engine, "cfg", None)
        if cfg is None:
            return {"choices": [], "current": "", "stt_provider": "", "wake": ""}
        choices = [part.strip() for part in cfg.get("LLM_MODEL_CHOICES", "").split(",") if part.strip()]
        return {"choices": choices, "current": cfg.get("LLM_MODEL", ""),
                "stt_provider": cfg.get("STT_PROVIDER", ""), "wake": cfg.get("WAKE_WORD", "")}

    async def _model_select(self, payload: dict) -> None:
        """Remember the chosen model for the next turn. The value stays in memory."""
        cfg = getattr(self.engine, "cfg", None)
        model = str((payload or {}).get("model") or "").strip()
        if cfg is None or not model:
            return
        choices = [part.strip() for part in cfg.get("LLM_MODEL_CHOICES", "").split(",") if part.strip()]
        if model not in choices:
            return
        cfg.set("LLM_MODEL", model)
        self._publish()

    async def _tab(self, payload: dict) -> None:
        await self._stop_voice_take()
        tab = str((payload or {}).get("tab") or "voice")
        if tab in TABS:
            self.tab = tab
        self.open = True
        self.notice = ""
        self.pending = None
        self._publish()
        await self._refresh()
        self._publish()

    # consent and confirmation ------------------------------------------------
    async def _consent(self, payload: dict) -> None:
        kind = str((payload or {}).get("kind") or "")
        value = (payload or {}).get("value") is True

        async def go():
            self.consent.set(kind, value)
            self.notice = ""
        await self._guard(go())

    def _ask(self, kind: str, text: str, **args) -> None:
        self.pending = {"kind": kind, "text": text, **args}
        self.notice = ""

    async def _confirm(self, _payload: dict) -> None:
        pending, self.pending = self.pending, None
        if pending is None:
            kind = "face_link" if self.face.state().get("link") else ""
            pending = {"kind": kind} if kind else None
        if pending is None:
            self._publish()
            return

        async def go():
            kind = pending["kind"]
            if kind == "voice_delete":
                await self.voice.delete()
            elif kind == "face_delete":
                if self._linked_person(pending["profile_id"]):
                    raise ValueError("Deleting a linked face needs Face ID")
                await self.face.delete(pending["profile_id"])
            elif kind == "face_link":
                await self.face.link()
            elif kind == "card_remove":
                self.wallet.remove(pending["token"])
            elif kind == "memory_forget_all":
                await self.memory.forget_all()
        await self._guard(go())

    async def _cancel(self, _payload: dict) -> None:
        if self.pending is not None:
            self.pending = None
        elif self.face.state().get("link"):
            self.face.dismiss()
        self._publish()

    # profiles and phone ------------------------------------------------------
    def _gate(self) -> PhoneChange:
        if self.change is None:
            raise ValueError("Profiles are not available on this device")
        return self.change

    async def _profile_save(self, payload: dict) -> None:
        payload = payload or {}

        async def go():
            self._gate()
            self.profiles.upsert(str(payload.get("id") or ""), str(payload.get("name") or ""),
                                 str(payload.get("role") or ""))
            self.notice = ""
        await self._guard(go())

    async def _profile_make_driver(self, payload: dict) -> None:
        async def go():
            await self._gate().make_driver(str((payload or {}).get("id") or ""))
        await self._guard(go())

    async def _profile_remove(self, payload: dict) -> None:
        async def go():
            await self._gate().remove(str((payload or {}).get("id") or ""))
        await self._guard(go())

    async def _profile_link_face(self, payload: dict) -> None:
        payload = payload or {}

        async def go():
            await self._gate().link_face(str(payload.get("id") or ""), str(payload.get("face_id") or ""))
        await self._guard(go())

    async def _profile_unlink_face(self, payload: dict) -> None:
        async def go():
            await self._gate().unlink_face(str((payload or {}).get("id") or ""))
        await self._guard(go())

    def _linked_person(self, face_id: str) -> str | None:
        """The person profile whose Face ID must approve deleting this face, or None (tap confirm is enough)."""
        if self.profiles is None or not face_id or not self._face_lookup(face_id):
            return None
        return self.profiles.linked_to(face_id)

    async def _phone_submit(self, payload: dict) -> None:
        payload = payload or {}

        async def go():
            await self._gate().submit_phone(str(payload.get("id") or ""), str(payload.get("phone") or ""))
        await self._guard(go())

    async def _phone_code(self, payload: dict) -> None:
        async def go():
            await self._gate().submit_code(str((payload or {}).get("code") or ""))
        await self._guard(go())

    async def _phone_cancel(self, _payload: dict) -> None:
        if self.change is not None:
            await self.change.cancel()
        self.notice = ""
        self._publish()

    # voice -------------------------------------------------------------------
    async def _voice_start(self, payload: dict) -> None:
        await self._guard(self.voice.start(str((payload or {}).get("name") or "Driver")))

    async def _voice_cancel(self, _payload: dict) -> None:
        await self.voice.cancel()
        self._publish()

    async def _voice_take(self, _payload: dict) -> None:
        async def go():
            self.voice.take()
        await self._guard(go())

    async def _voice_rename(self, payload: dict) -> None:
        await self._guard(self.voice.rename(str((payload or {}).get("name") or "")))

    async def _voice_delete(self, _payload: dict) -> None:
        self._ask("voice_delete", "Delete your Voice ID? Voice payments will fall back to the other checks.")
        self._publish()

    # face --------------------------------------------------------------------
    async def _face_start(self, payload: dict) -> None:
        payload = payload or {}
        await self._guard(self.face.start(str(payload.get("name") or ""), payload.get("profile_id") or "new"))

    async def _face_select(self, payload: dict) -> None:
        await self._guard(self.face.select(str((payload or {}).get("profile_id") or "")))

    async def _face_rename(self, payload: dict) -> None:
        payload = payload or {}
        await self._guard(self.face.rename(str(payload.get("profile_id") or ""), str(payload.get("name") or "")))

    async def _face_delete(self, payload: dict) -> None:
        pid = str((payload or {}).get("profile_id") or "")
        person = self._linked_person(pid)
        if person:
            self.tab = "profile"
            self.pending = None

            async def gated():
                await self._gate().delete_face(person, pid)
            await self._guard(gated())
            return
        name = next((p["name"] for p in self.face.state().get("profiles", []) if p.get("id") == pid), "")
        self._ask("face_delete", f"Delete the face profile {name}?".replace(" ?", "?") if name else
                  "Delete this face profile?", profile_id=pid)
        self._publish()

    async def _face_dismiss(self, _payload: dict) -> None:
        self.face.dismiss()
        self._publish()

    # cards -------------------------------------------------------------------
    async def _card_add(self, payload: dict) -> None:
        payload = payload or {}

        async def go():
            last4 = str(payload.get("last4") or "").strip()
            if not re.fullmatch(r"\d{4}", last4):
                raise ValueError("Enter only the last four digits of the card.")
            expiry = str(payload.get("expiry") or "").strip()
            if not re.fullmatch(r"\d{2}/\d{2}", expiry):
                raise ValueError("Expiry must look like MM/YY.")
            brand = str(payload.get("brand") or "Visa").strip() or "Visa"
            card = self.wallet.add(brand, last4, expiry, default=bool(payload.get("default")))
            label = str(payload.get("label") or "").strip()
            if label:
                self.wallet.edit(card.token, label=label)
            self.notice = ""
        await self._guard(go())

    async def _card_edit(self, payload: dict) -> None:
        payload = payload or {}

        async def go():
            self.wallet.edit(str(payload.get("token") or ""), label=payload.get("label"),
                             expiry=payload.get("expiry"))
            self.notice = ""
        await self._guard(go())

    async def _card_remove(self, payload: dict) -> None:
        token = str((payload or {}).get("token") or "")
        card = self.wallet.get(token) if self.wallet is not None else None
        self._ask("card_remove", f"Remove {card.label}?" if card else "Remove this card?", token=token)
        self._publish()

    async def _card_default(self, payload: dict) -> None:
        async def go():
            self.wallet.set_default(str((payload or {}).get("token") or ""))
        await self._guard(go())

    # memory ------------------------------------------------------------------
    async def _forget(self, payload: dict) -> None:
        await self._guard(self.memory.forget(str((payload or {}).get("field") or "")))

    async def _forget_all(self, _payload: dict) -> None:
        self._ask("memory_forget_all", "Forget everything Nova remembers about you, including past conversations?")
        self._publish()


def _profiles(engine) -> Profiles | None:
    cfg = getattr(engine, "cfg", None)
    if cfg is None:
        return None
    return Profiles(data_dir(), vault_root=ROOT, cfg=cfg, engine=engine)


def _wallet(engine) -> Wallet | None:
    payment = getattr(engine, "payment", None)
    return getattr(payment, "wallet", None)
