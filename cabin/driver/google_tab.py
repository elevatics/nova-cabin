"""Google row of the profile editor: connect, cancel, disable and disconnect for one person profile.

State per profile is ``{connected, email, busy, error, services}`` when Google is installed. ``services``
maps each app to ``{granted, enabled, needs_permission}``, and a missing grant adds ``action: "Reconnect"``.
A sign-in runs in the background so the sheet stays live; its outcome or its one-sentence failure comes
back through ``on_change``. The row is absent (``available`` false) when the engine has no Google service.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
from collections.abc import Callable

from ..google.account import GoogleError

log = logging.getLogger("driver.google")

FAILED = "Google sign-in failed."


def mask_email(email: str) -> str:
    """``asha@elevatics.ai`` becomes ``a…@elevatics.ai``. Anything without a local part is blank."""
    address = (email or "").strip()
    at = address.find("@")
    if at < 1:
        return ""
    return address[0] + "…" + address[at:]


def _with_reconnect(services: dict) -> dict:
    """A connected app that is missing scopes offers Reconnect, which is a single-app connect."""
    shown = {}
    for name, info in services.items():
        if isinstance(info, dict) and info.get("needs_permission"):
            shown[name] = {**info, "action": "Reconnect"}
        else:
            shown[name] = info
    return shown


class GoogleRow:
    def __init__(self, engine, on_change: Callable[[], None]) -> None:
        self.engine = engine
        self._on_change = on_change
        self._busy: str = ""
        self._task: asyncio.Task | None = None
        self._errors: dict[str, str] = {}
        self._challenges: dict[str, dict[str, str]] = {}

    @property
    def service(self):
        return getattr(self.engine, "google", None)

    def state(self, pid: str) -> dict:
        google = self.service
        if google is None:
            return {"available": False, "connected": False, "email": "", "busy": False, "error": ""}
        try:
            st = google.status(pid)
        except ValueError:
            st = {"connected": False, "email": ""}
        services: dict = {}
        report = getattr(google, "services", None)
        if report is not None:
            try:
                services = _with_reconnect(report(pid))
            except ValueError:
                services = {}
        ch = self._challenges.get(pid) or {}
        return {"available": True, "connected": bool(st["connected"]),
                "email": mask_email(str(st["email"] or "")),
                "busy": self._busy == pid, "error": self._errors.get(pid, ""), "services": services,
                "qr_url": str(ch.get("qr_url") or ""), "qr_image": str(ch.get("qr_image") or ""),
                "app_label": str(ch.get("app_label") or "")}

    def handlers(self) -> dict:
        return {"driver_google_connect": self.connect, "driver_google_disconnect": self.disconnect,
                "driver_google_cancel": self.cancel, "driver_google_disable": self.disable,
                "driver_google_enable": self.enable}

    async def connect(self, payload: dict) -> None:
        payload = payload or {}
        pid = str(payload.get("id") or "")
        service = payload.get("service")
        service = service if isinstance(service, str) else ""
        google = self.service
        if google is None or self._busy:
            return
        self._errors.pop(pid, None)
        self._challenges.pop(pid, None)
        self._busy = pid
        self._task = asyncio.ensure_future(self._run_connect(google, pid, service))
        self._on_change()

    async def _run_connect(self, google, pid: str, service: str) -> None:
        def on_challenge(ch: dict[str, str]) -> None:
            self._challenges[pid] = {
                "qr_url": str(ch.get("qr_url") or ""),
                "qr_image": str(ch.get("qr_image") or ""),
                "app_label": str(ch.get("app_label") or ""),
            }
            self._on_change()

        kw: dict = {}
        try:
            sig = inspect.signature(google.connect)
            if "on_auth_challenge" in sig.parameters:
                kw["on_auth_challenge"] = on_challenge
        except (TypeError, ValueError):
            pass

        try:
            if service:
                await google.connect(pid, service=service, **kw)
            else:
                log.info("google connect for profile %s: identity only", pid)
                await google.connect(pid, **kw)
        except asyncio.CancelledError:
            raise
        except GoogleError as e:
            self._errors[pid] = str(e)
        except Exception:                                            # noqa: BLE001
            log.warning("google sign-in failed unexpectedly", exc_info=False)
            self._errors[pid] = FAILED
        finally:
            self._busy = ""
            self._challenges.pop(pid, None)
            self._on_change()

    async def disable(self, payload: dict) -> None:
        payload = payload or {}
        pid = str(payload.get("id") or "")
        service = payload.get("service")
        service = service if isinstance(service, str) else ""
        google = self.service
        if google is None or not service:
            return
        self._errors.pop(pid, None)
        try:
            await google.disable(pid, service)
        except GoogleError as e:
            self._errors[pid] = str(e)
        except Exception:                                            # noqa: BLE001
            log.warning("google disable failed unexpectedly", exc_info=False)
            self._errors[pid] = "Google could not be turned off."
        self._on_change()

    async def enable(self, payload: dict) -> None:
        payload = payload or {}
        pid = str(payload.get("id") or "")
        service = payload.get("service")
        service = service if isinstance(service, str) else ""
        google = self.service
        if google is None or not service:
            return
        self._errors.pop(pid, None)
        try:
            await google.enable(pid, service)
        except GoogleError as e:
            self._errors[pid] = str(e)
        except Exception:                                            # noqa: BLE001
            log.warning("google enable failed unexpectedly", exc_info=False)
            self._errors[pid] = "Google could not be turned on."
        self._on_change()

    async def cancel(self, _payload: dict | None = None) -> None:
        task, self._task = self._task, None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        self._busy = ""
        self._challenges.clear()
        self._on_change()

    async def disconnect(self, payload: dict) -> None:
        pid = str((payload or {}).get("id") or "")
        google = self.service
        if google is None:
            return
        self._errors.pop(pid, None)
        try:
            await google.disconnect(pid)
        except GoogleError as e:
            self._errors[pid] = str(e)
        except Exception:                                            # noqa: BLE001
            log.warning("google disconnect failed unexpectedly", exc_info=False)
            self._errors[pid] = "Google could not be disconnected."
        self._on_change()
