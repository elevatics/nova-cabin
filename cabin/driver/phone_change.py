"""Face-ID-gated profile changes: set a phone number, become the driver, remove a profile that has a number.

Fixed code; the assistant is never involved. The stages are ``review`` -> ``face`` -> ``code`` (when
``PHONE_CONFIRM_SMS`` is on, for a new number) -> ``done``. Only a real verifier result of "verified" from the
face that belongs to the profile continues. A missing verifier, a spoof, a different face, a timeout or an
error refuses the change and leaves the vault untouched. Three failures cancel the change.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Callable
from typing import Any

from .profiles import Profiles, normalise_phone

log = logging.getLogger("driver.phone")

MAX_FAILURES = 3
FACE_TIMEOUT_S = 25.0
SIM_LABEL = "Simulated check — not a real Face ID"
OPS = ("phone", "driver", "remove", "link", "unlink", "face_delete")
STALE_LINK = "Linked face is missing — re-enroll it in the Face tab with the same name, or remove the profile"
BUSY = ("face", "code")


class _Refused(Exception):
    """A gate said no. ``counts`` says whether it burns one of the three attempts."""

    def __init__(self, reason: str, counts: bool = True):
        super().__init__(reason)
        self.reason, self.counts = reason, counts


class _Host:
    """The slice of the payment host the DriveOS verifier calls: the face caption goes to the sheet, a code
    request from DriveAuth is declined (this flow runs its own SMS check), and there is no purchase to describe."""

    def __init__(self, change: PhoneChange):
        self._change = change

    async def announce(self, text: str) -> None:
        return None

    def set_capturing(self, on: bool) -> None:
        return None

    def set_status(self, stage: str, challenge: str | None, detail: str) -> None:
        if stage == "otp":
            return
        self._change.caption = detail or ""
        self._change.on_change()

    def set_risk(self, risk: dict) -> None:
        return None

    def payment_context(self) -> dict[str, Any]:
        return {"amount": 0.0, "merchant": "Profile change", "known": True}

    async def otp_roundtrip(self, timeout_s: float) -> bool:
        return False

    async def hold_face_result(self, states: tuple[str, ...] = ("verified", "failed")) -> None:
        return None


class PhoneChange:
    def __init__(self, engine, profiles: Profiles, *, face_user: Callable[[str], str | None],
                 face_lookup: Callable[[str], str | None] | None = None,
                 face_ids: Callable[[], list[str]] | None = None,
                 face_delete: Callable[[str], Any] | None = None, otp_factory: Callable[[], Any] | None = None, on_change: Callable[[], None] | None = None,
                 on_notice: Callable[[str], None] | None = None, timeout_s: float = FACE_TIMEOUT_S):
        self.engine = engine
        self.profiles = profiles
        self._face_user = face_user                  # person profile id -> the F455 user of its linked face
        self._face_lookup = face_lookup or face_user  # face profile id -> F455 user
        self._face_ids = face_ids or (list)     # the enrolled face-tab profile ids
        self._autolink = ""              # the one unlinked face this change links when it passes
        self._face_delete = face_delete              # async: remove the face-tab profile and its enrolled user
        self._otp_factory = otp_factory
        self.on_change = on_change or (lambda: None)
        self._notice = on_notice or (lambda _m: None)
        self.timeout_s = timeout_s
        self.stage = "idle"
        self.op = ""
        self.id = ""
        self.message = ""
        self.caption = ""
        self.failures = 0
        self._face_id = ""               # the face profile a "link" change will attach
        self._phone = ""                 # the pending number, never exposed in the snapshot
        self._otp: Any = None
        self._challenge: Any = None
        self._task: asyncio.Task | None = None

    # state -------------------------------------------------------------------
    def state(self) -> dict:
        return {"stage": self.stage, "op": self.op, "id": self.id, "message": self.message,
                "caption": self.caption, "failures": self.failures, "max_failures": MAX_FAILURES,
                "phone_masked": f"•••• {self._phone[-4:]}" if self._phone else "", "sim": self._sim()}

    def _sim(self) -> bool:
        return bool(getattr(self._bridge(), "simulated", False))

    def _bridge(self):
        return getattr(getattr(self.engine, "payment", None), "bridge", None)

    def _confirm_sms(self) -> bool:
        cfg = getattr(self.engine, "cfg", None)
        return cfg.flag("PHONE_CONFIRM_SMS", True) if cfg is not None else True

    def _set(self, stage: str, message: str = "") -> None:
        self.stage, self.message = stage, message
        self.on_change()

    def _reset(self) -> None:
        self._phone, self._otp, self._challenge, self.caption = "", None, None, ""
        self._face_id = self._autolink = ""

    # entry points ------------------------------------------------------------
    async def submit_phone(self, id: str, phone: str) -> None:
        number = normalise_phone(phone)
        self._begin("phone", id)
        self._phone = number
        self._launch()

    async def make_driver(self, id: str) -> None:
        self._begin("driver", id)
        self._launch()

    async def link_face(self, id: str, face_id: str) -> None:
        """Link a face profile to a person profile. The live face must be the one being linked; a profile that
        already has a face can only be re-linked to that same face, by that face."""
        item = self._item(id)
        face_id = str(face_id or "")
        new_user = self._face_lookup(face_id) if face_id else None
        if not new_user:
            raise ValueError("That face isn't enrolled. Enroll it in the Face tab first.")
        self.profiles.check_face_free(id, face_id)
        cur = self._face_user(id) if item.get("face_id") else None
        if item.get("face_id") and not cur:
            raise ValueError(STALE_LINK)
        if cur and cur != new_user:
            raise ValueError("Ask the profile owner to re-link the face")
        self._begin("link", id)
        self._face_id = face_id
        self._launch()

    async def unlink_face(self, id: str) -> None:
        """Detach the face from a profile. Needs the currently linked face."""
        item = self._item(id)
        if not item.get("face_id"):
            raise ValueError("No face is linked to this profile")
        if not self._face_user(id):
            raise ValueError(STALE_LINK)
        self._begin("unlink", id)
        self._launch()

    async def delete_face(self, id: str, face_id: str) -> None:
        """Delete a face-tab profile that is linked to person profile ``id``. Needs that face; on success the face
        is deleted and the link cleared."""
        self._item(id)
        face_id = str(face_id or "")
        if not self._face_lookup(face_id):
            raise ValueError(STALE_LINK)
        self._begin("face_delete", id)
        self._face_id = face_id
        self._launch()

    async def remove(self, id: str) -> None:
        """Remove a profile. One with no number stored has nothing to protect and goes at once."""
        item = self._item(id)
        if not item.get("phone_last4"):
            self.profiles.remove(id)
            self._set("done", "Profile removed")
            self._notice("Profile removed")
            return
        self._begin("remove", id)
        self._launch()

    async def submit_code(self, code: str) -> None:
        if self.stage != "code" or self._otp is None:
            raise ValueError("There is no code to check right now")
        code = "".join(ch for ch in str(code or "") if ch.isdigit())
        if not code:
            raise ValueError("Enter the code")
        try:
            outcome = await _maybe(self._otp.verify(self._challenge.challenge_id, code))
            ok = bool(getattr(outcome, "success", False))
        except Exception as e:                                        # noqa: BLE001
            log.warning("code check failed: %s", type(e).__name__)
            ok = False
        if not ok:
            self._fail("That code didn't match. Your number is unchanged.", counts=True)
            return
        self._commit()

    async def cancel(self) -> None:
        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()
        active = self.stage in ("face", "code", "review")
        self._reset()
        self.failures = 0
        self.op = self.id = ""
        self._set("idle", "Change cancelled" if active else "")

    async def wait(self) -> None:
        """Wait for the running gate (for callers and tests)."""
        task = self._task
        if task is not None:
            await asyncio.gather(task, return_exceptions=True)

    # internals ---------------------------------------------------------------
    def _item(self, id: str) -> dict:
        item = next((p for p in self.profiles.all() if p["id"] == id), None)
        if item is None:
            raise ValueError("Unknown profile")
        return item

    def _begin(self, op: str, id: str) -> None:
        if self.stage in BUSY:
            raise ValueError("Finish or cancel the current change first")
        item = self._item(id)
        if op == "driver" and item["role"] == "driver":
            raise ValueError("That profile is already the driver")
        if self.id != id or self.op != op:
            self.failures = 0
        self._reset()
        self.op, self.id = op, id

    def _launch(self) -> None:
        self._set("face", "")
        self._task = asyncio.ensure_future(self._run())

    async def _run(self) -> None:
        try:
            await self._face_gate()
            if self.op == "face_delete":
                await self._delete_face()
            if self.op == "phone" and self._confirm_sms():
                await self._send_code()
                return
            self._commit()
        except _Refused as r:
            self._fail(r.reason, counts=r.counts)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.exception("profile change failed")
            self._fail(f"Something went wrong: {type(e).__name__}", counts=True)

    def _fail(self, reason: str, *, counts: bool) -> None:
        if counts:
            self.failures += 1
        self._otp = self._challenge = None
        self.caption = ""
        if self.failures >= MAX_FAILURES:
            self._phone = ""
            self._set("cancelled", "Too many failed attempts, so I cancelled the change.")
            self._notice("Too many failed attempts. Nothing was changed.")
            return
        self._set("review", reason)
        self._notice(reason)

    # gate 1: the right face --------------------------------------------------
    async def _face_gate(self) -> None:
        bridge = self._bridge()
        if bridge is None:
            raise _Refused("Face ID isn't available, so I can't change this.", counts=False)
        sim = bool(getattr(bridge, "simulated", False))
        if sim and not getattr(self.engine, "explicit_sim", False):
            raise _Refused("Face ID isn't available, so I can't change this.", counts=False)
        want = self._expected_user()
        known = {} if want or sim else self._identifiable()
        if not want and not sim and not known:
            raise _Refused(self._no_face_reason(), counts=False)
        verifier = bridge.verifier_for("face", _Host(self))
        if verifier is None:
            raise _Refused("The face camera isn't available, so I can't change this.", counts=False)
        rung = getattr(verifier, "rung", None)
        if rung is not None and hasattr(rung, "last"):
            rung.last = None
        seen: dict[str, str | None] = {}
        if sim:
            restore = lambda: None
        elif want:
            restore = _expect(rung, want)
        else:
            restore = _identify(rung, known, seen)
        if not sim and not want and restore is None:
            raise _Refused("This camera can't recognise faces here. Choose your face in the Face row.", counts=False)
        self.caption = SIM_LABEL if sim else "Look at the camera"
        self.on_change()
        try:
            result = await asyncio.wait_for(verifier.verify(self.timeout_s), self.timeout_s + 5)
        except TimeoutError:
            raise _Refused("I couldn't see your face in time.") from None
        except asyncio.CancelledError:
            raise
        except Exception as e:                                        # noqa: BLE001
            log.warning("face check error: %s", type(e).__name__)
            raise _Refused("The face check failed. Try again.") from None
        finally:
            restore()
        last = getattr(rung, "last", None)
        if getattr(result, "success", False) is not True:
            if getattr(last, "spoof_detected", False):
                raise _Refused("That didn't pass the liveness check.")
            if not want and seen.get("user") and seen["user"] not in known:
                raise _Refused("That face doesn't belong to this profile.")
            raise _Refused(getattr(result, "detail", "") or "Face didn't match")
        if not sim:
            matched = getattr(last, "user_id", None) if getattr(last, "matched", False) else None
            if not want and matched and matched == seen.get("user") and matched in known:
                self._autolink = known[matched]                       # recognised: link this face on commit
            elif not matched or matched != want:
                raise _Refused("That face doesn't belong to this profile.")

    def _expected_user(self) -> str | None:
        if self.op == "link":
            current = self._face_user(self.id) if self._item(self.id).get("face_id") else None
            return current or self._face_lookup(self._face_id)
        if self.op == "face_delete":
            return self._face_lookup(self._face_id)
        self._autolink = ""
        user = self._face_user(self.id)
        if user or self.op not in ("phone", "driver") or self._item(self.id).get("face_id"):
            return user
        return None

    def _identifiable(self) -> dict[str, str]:
        """Camera user -> face-tab id for the faces this change may link by recognising them: a phone or driver
        change on a profile with no face yet, and only faces no other profile owns."""
        if self.op not in ("phone", "driver") or self._item(self.id).get("face_id"):
            return {}
        return {u: f for f in self._free_faces() if (u := self._face_lookup(f))}

    def _free_faces(self) -> list[str]:
        taken = {p.get("face_id") for p in self.profiles.all() if p.get("face_id")}
        return [f for f in self._face_ids() if f and f not in taken and self._face_lookup(f)]

    def _no_face_reason(self) -> str:
        if self._item(self.id).get("face_id"):
            return "The linked face is missing. Re-enroll it in the Face tab."
        return "Enroll your face in the Face tab first."

    async def _delete_face(self) -> None:
        if self._face_delete is None:
            raise _Refused("I can't delete faces right now.", counts=False)
        try:
            await _maybe(self._face_delete(self._face_id))
        except Exception as e:                                        # noqa: BLE001
            log.warning("face delete failed: %s", type(e).__name__)
            raise _Refused("The face could not be deleted. Nothing was changed.", counts=False) from None

    # gate 2: a code at the new number ----------------------------------------
    async def _send_code(self) -> None:
        service = self._otp_factory() if self._otp_factory is not None else None
        if service is None:
            raise _Refused("I can't send a code right now, so I can't change the number.", counts=False)
        try:
            self._challenge = await _maybe(service.issue(self._phone, "phone number change"))
        except Exception as e:                                        # noqa: BLE001
            log.warning("code not sent: %s", type(e).__name__)
            from ..flows.adapters import CodeNotSent
            text = str(e) if isinstance(e, CodeNotSent) else "The code couldn't be sent. Check the number and try again."
            raise _Refused(text, counts=False) from None
        self._otp = service
        self._set("code", f"I sent a code to the number ending {self._phone[-4:]}.")

    # commit ------------------------------------------------------------------
    def _commit(self) -> None:
        op, id = self.op, self.id
        try:
            if self._autolink and op in ("phone", "driver"):
                self.profiles.link_face(id, self._autolink)
            if op == "phone":
                self.profiles.set_phone(id, self._phone)
                last4 = self._phone[-4:]
                msg = f"Phone updated (•••• {last4})"
                self._rewire()
            elif op == "driver":
                self.profiles.make_driver(id)
                msg = "Driver changed"
                self._rewire()
            elif op == "unlink":
                self.profiles.unlink_face(id)
                msg = "Face unlinked"
            elif op == "face_delete":
                self.profiles.unlink_face(id)
                msg = "Face deleted"
            elif op == "link":
                self.profiles.link_face(id, self._face_id)
                msg = "Face linked"
            else:
                self.profiles.remove(id)
                msg = "Profile removed"
        except Exception as e:
            log.exception("profile change could not be saved")
            self._fail(f"Could not save: {type(e).__name__}", counts=False)
            return
        self._reset()
        self.failures = 0
        self._set("done", msg)
        self._notice(msg)

    def _rewire(self) -> None:
        """A first number lets the payment code adapter exist; build it now so no restart is needed."""
        try:
            from ..flows.adapters import rewire_verify
            rewire_verify(self.engine)
        except Exception:
            log.exception("could not rebuild the code adapter")


async def _maybe(value):
    return await value if inspect.isawaitable(value) else value


def _identify(rung, known: dict[str, str], seen: dict):
    """Let the face rung accept whichever of ``known`` users the camera recognises, for one check.

    The F455 rung reads its expected user only after the camera has answered (match, liveness and spoof checks
    all done), so the expected user can be the one just recognised, if it is among ``known``. Returns the undo,
    or None when the rung is not one that works this way."""
    client = getattr(rung, "client", None)
    if rung is None or client is None or not hasattr(rung, "_expected") or not callable(getattr(client, "authenticate", None)):
        return None
    original, old = client.authenticate, rung._expected
    original_async = getattr(client, "scan_async", None)

    def note(r):
        seen["user"] = r.user_id if getattr(r, "matched", False) else None
        return r

    def authenticate(timeout_s):
        return note(original(timeout_s))
    client.authenticate = authenticate
    if callable(original_async):
        async def scan_async(timeout_s=5.0):
            return note(await original_async(timeout_s))
        client.scan_async = scan_async
    rung._expected = lambda: seen.get("user") if seen.get("user") in known else None

    def undo():
        rung._expected = old
        for name, fallback in (("authenticate", original), ("scan_async", original_async)):
            if fallback is None:
                continue
            try:
                delattr(client, name)                                 # back to the class method
            except AttributeError:
                setattr(client, name, fallback)
    return undo


def _expect(rung, user_id: str | None):
    """Make the face rung accept this profile's face for one check; returns the undo."""
    if rung is None or not hasattr(rung, "_expected"):
        return lambda: None
    old = rung._expected
    rung._expected = lambda: user_id
    return lambda: setattr(rung, "_expected", old)
