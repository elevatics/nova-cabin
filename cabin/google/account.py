"""The Google account service, installed as ``engine.google``.

``connect(pid, via="screen", service=None)`` opens the system browser on Google's consent page, receives the
redirect on the loopback listener and stores the refresh token for person profile ``pid``. ``service`` names one
app; omitted, every app is requested. A single app that comes back short of its scopes leaves the saved token
untouched. An all-apps sign-in stores whatever was granted. The same Google account keeps earlier grants when
one app is added. A different account replaces the saved token only when both addresses are non-empty and
differ; a blank stored address adopts the new one and keeps earlier grants. ``via="phone"`` is not available yet.
``disconnect(pid)`` revokes the token and deletes the file. ``services(pid)`` reports each app as granted,
enabled, or needing permission. ``disable(pid, svc)`` turns one app off, after the same identity check as
disconnect, and revokes the account when no granted app is left on. ``access_token(pid)`` returns a live
access token, refreshing it when under a minute is left; refreshes are serialised per profile and do not
change scopes or which apps are turned off.

Identity check seam: ``gate`` is an optional callable ``gate(pid, action) -> bool`` (sync or async) awaited before
``connect``, ``disable`` and ``disconnect`` (``action`` is ``"connect"`` or ``"disconnect"``). It defaults to
allowing everything; a later Face ID check plugs in here without changing this module.

Errors are one plain sentence. A token, code, verifier or client secret never appears in an error or a log line.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
import time
from collections.abc import Awaitable, Callable
from datetime import datetime

import httpx

from . import loopback, oauth, qr
from .tokens import StoredAccount, TokenStore, TokenStoreError

log = logging.getLogger("google")

REFRESH_MARGIN_S = 60.0


class GoogleError(RuntimeError):
    """A failure with a sentence that is safe to show or speak."""


class GoogleNotConnected(GoogleError):
    pass


def default_open_url(url: str, browser: str = "") -> bool:
    """Open ``url`` via ``OAUTH_BROWSER`` (or Qt/webbrowser default)."""
    return oauth.open_oauth_browser(url, browser)


Gate = Callable[[str, str], "bool | Awaitable[bool]"]


class GoogleAccount:
    def __init__(self, cfg, http: httpx.AsyncClient, store: TokenStore | None = None, *,
                 open_url: Callable[[str], object] | None = None, gate: Gate | None = None) -> None:
        self._cfg = cfg
        self._http = http
        self.store = store or TokenStore()
        self._custom_open_url = open_url is not None
        self._open_url = open_url or default_open_url
        self._gate = gate
        self._access: dict[tuple[str, str], tuple[str, float]] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._connecting: set[str] = set()
        self.on_disconnect: list[Callable[[str], object]] = []   # purge hooks for data derived from the account

    def __repr__(self) -> str:
        return "GoogleAccount()"

    # ── configuration ──
    @property
    def scopes(self) -> tuple[str, ...]:
        return oauth.parse_scopes(self._cfg.get("GOOGLE_SCOPES"))

    @property
    def redirect_uri(self) -> str:
        return self._cfg.get("GOOGLE_OAUTH_REDIRECT_URI", loopback.DEFAULT_REDIRECT)

    @property
    def allowed_hd(self) -> str:
        return self._cfg.get("GOOGLE_ALLOWED_HD", "").strip().lower()

    @property
    def relay_url(self) -> str:
        return (self._cfg.get("GOOGLE_OAUTH_RELAY_URL") or self._cfg.get("GOOGLE_RELAY_URL") or "").strip().rstrip("/")

    @property
    def oauth_browser(self) -> str:
        return self._cfg.get("OAUTH_BROWSER", "").strip()

    def _client(self) -> tuple[str, str]:
        cid, secret = self._cfg.get("GOOGLE_OAUTH_CLIENT_ID"), self._cfg.get("GOOGLE_OAUTH_CLIENT_SECRET")
        if not cid or not secret:
            raise GoogleError("Google sign-in isn't set up on this device.")
        return cid, secret

    def _lock(self, pid: str) -> asyncio.Lock:
        return self._locks.setdefault(pid, asyncio.Lock())

    async def _allowed(self, pid: str, action: str) -> bool:
        if self._gate is None:
            return True
        ok = self._gate(pid, action)
        if inspect.isawaitable(ok):
            ok = await ok
        return bool(ok)

    # ── public ──
    def _account(self, pid: str) -> StoredAccount | None:
        try:
            return self.store.load(pid)
        except TokenStoreError:
            log.warning("google token file for %s cannot be opened", pid)
            return None

    def _service_account(self, pid: str, svc: str) -> StoredAccount | None:
        try:
            return self.store.load_service(pid, svc)
        except TokenStoreError:
            log.warning("google token file for %s/%s cannot be opened", pid, svc)
            return None

    def status(self, pid: str) -> dict:
        acct = self._account(pid)
        svcs = self.store.list_services(pid)
        if acct is None and not svcs:
            return {"connected": False, "email": ""}
        email = acct.email if acct and acct.email else ""
        if not email:
            for svc in svcs:
                sa = self._service_account(pid, svc)
                if sa and sa.email:
                    email = sa.email
                    break
        return {"connected": True, "email": email}

    def connected_apps(self, pid: str) -> list[str]:
        """Service names that are currently granted and enabled for ``pid``."""
        return [s for s, st in self.services(pid).items() if st["granted"] and st["enabled"]]

    def services(self, pid: str) -> dict[str, dict[str, bool]]:
        """Each app: granted when every scope is on its isolated token (or legacy token), and enabled."""
        acct = self._account(pid)
        disabled = set(acct.disabled) if acct else set()
        granted_scopes = acct.scopes if acct else ()
        legacy_has_app = acct is not None and any(
            not oauth.missing_scopes(granted_scopes, needed) for needed in oauth.SERVICE_SCOPES.values()
        )
        out: dict[str, dict[str, bool]] = {}
        for name, needed in oauth.SERVICE_SCOPES.items():
            svc_acct = self._service_account(pid, name)
            if svc_acct is not None:
                granted = not oauth.missing_scopes(svc_acct.scopes, needed)
                svc_off = name in svc_acct.disabled
                out[name] = {"granted": granted, "enabled": granted and not svc_off,
                             "needs_permission": not granted}
            elif acct is not None and legacy_has_app:
                granted = not oauth.missing_scopes(granted_scopes, needed)
                out[name] = {"granted": granted, "enabled": granted and name not in disabled,
                             "needs_permission": not granted}
            else:
                out[name] = {"granted": False, "enabled": False, "needs_permission": False}
        return out

    def service_enabled(self, pid: str, svc: str) -> bool:
        info = self.services(pid).get(svc)
        return bool(info and info["granted"] and info["enabled"])

    async def connect(
        self,
        pid: str,
        via: str = "screen",
        service: str | None = None,
        *,
        on_auth_challenge: Callable[[dict[str, str]], object] | None = None,
    ) -> dict:
        if via not in ("screen", "phone"):
            raise ValueError("via must be 'screen' or 'phone'")
        if via == "phone" and not self.relay_url:
            raise NotImplementedError("Connecting with a phone requires GOOGLE_OAUTH_RELAY_URL")
        if service == "":
            service = None
        self.store.path(pid)                                   # validates the id
        try:
            scopes = oauth.scopes_for(service)
        except KeyError:
            raise GoogleError("That Google app is not available.") from None
        client_id, client_secret = self._client()
        if not await self._allowed(pid, "connect"):
            raise GoogleError("Google sign-in was not allowed.")
        if pid in self._connecting:
            raise GoogleError("Google sign-in is already in progress.")
        self._connecting.add(pid)
        try:
            if self.relay_url:
                return await self._connect_relay(
                    pid,
                    client_id,
                    client_secret,
                    service,
                    scopes,
                    on_auth_challenge=on_auth_challenge,
                )
            return await self._connect_screen(pid, client_id, client_secret, service, scopes)
        finally:
            self._connecting.discard(pid)

    def _open_auth_browser(self, url: str) -> None:
        if self._custom_open_url:
            self._open_url(url)
        else:
            oauth.open_oauth_browser(url, self.oauth_browser)

    async def _finish_code_exchange(
        self,
        pid: str,
        client_id: str,
        client_secret: str,
        service: str | None,
        scopes: tuple[str, ...],
        code: str,
        redirect_uri: str,
        verifier: str,
        hd: str,
    ) -> dict:
        try:
            prior = self.store.load_service(pid, service) if service else self.store.load(pid)
        except TokenStoreError:
            prior = None
        try:
            tok = await oauth.exchange_code(
                self._http,
                client_id=client_id,
                client_secret=client_secret,
                code=code,
                redirect_uri=redirect_uri,
                verifier=verifier,
                old_refresh=prior.refresh_token if prior else "",
            )
            info = await oauth.userinfo(self._http, tok.access_token)
        except oauth.OAuthError as e:
            log.warning("google sign-in failed: %s", e.code)
            raise GoogleError("Google sign-in failed.") from None
        if hd:
            got_hd = str(info.get("hd") or "").strip().lower()
            got_email = str(info.get("email") or "").strip().lower()
            if got_hd != hd and not got_email.endswith(f"@{hd}"):
                await self._revoke_quietly(tok.refresh_token)
                raise GoogleError(f"Please sign in with your @{hd} Google account.")
        await self._store_grant(pid, tok, info, service, scopes)
        log.info("google connected for profile %s%s", pid, f" ({service})" if service else " (identity)")
        return self.status(pid)

    async def _connect_relay(
        self,
        pid: str,
        client_id: str,
        client_secret: str,
        service: str | None,
        scopes: tuple[str, ...],
        *,
        on_auth_challenge: Callable[[dict[str, str]], object] | None = None,
    ) -> dict:
        pkce = oauth.new_pkce()
        relay = self.relay_url
        cfg_redirect = self.redirect_uri.strip()
        init_redirect = cfg_redirect if cfg_redirect.startswith("https://") else f"{relay}/callback"
        hd = self.allowed_hd
        url = oauth.auth_url(client_id, init_redirect, pkce, scopes, include_granted=False, hd=hd)
        app_label = oauth.SERVICE_LABELS.get(service or "", service or "Google Account")
        try:
            session = await oauth.create_relay_session(self._http, relay, auth_url=url, app_label=app_label)
        except oauth.OAuthError as e:
            log.warning("google QR relay session failed: %s", e.code)
            raise GoogleError("Could not start phone Google sign-in.") from None

        if on_auth_challenge is not None:
            qr_image = qr.make_qr_data_uri(session.qr_url)
            res = on_auth_challenge(
                {
                    "qr_url": session.qr_url,
                    "qr_image": qr_image,
                    "app_label": app_label,
                }
            )
            if inspect.isawaitable(res):
                await res

        browser = self.oauth_browser
        if browser and browser.lower() not in ("none", "off", "false", "0"):
            oauth.open_oauth_browser(session.qr_url, browser)

        try:
            code = await oauth.poll_relay_session(
                self._http,
                relay,
                session_id=session.session_id,
                poll_secret=session.poll_secret,
                expected_state=pkce.state,
            )
        except oauth.OAuthError as e:
            msg = {
                "denied": "Google sign-in was cancelled.",
                "timeout": "Google sign-in timed out.",
            }.get(e.code, "Google sign-in failed.")
            raise GoogleError(msg) from None

        return await self._finish_code_exchange(
            pid,
            client_id,
            client_secret,
            service,
            scopes,
            code,
            session.callback_url or init_redirect,
            pkce.verifier,
            hd,
        )

    async def _connect_screen(self, pid: str, client_id: str, client_secret: str,
                              service: str | None, scopes: tuple[str, ...]) -> dict:
        pkce = oauth.new_pkce()
        uri = {}
        try:
            want_port, path = loopback.parse_redirect(self.redirect_uri)
        except ValueError:
            raise GoogleError("The Google redirect address is not valid.") from None

        hd = self.allowed_hd

        def ready(port: int) -> None:
            uri["v"] = loopback.redirect_uri(port, path) if want_port == 0 else self.redirect_uri
            self._open_auth_browser(oauth.auth_url(client_id, uri["v"], pkce, scopes, include_granted=False, hd=hd))

        try:
            code = await loopback.wait_for_code(pkce.state, port=want_port, path=path, on_ready=ready)
        except loopback.LoopbackError as e:
            raise GoogleError({"denied": "Google sign-in was cancelled.",
                               "timeout": "Google sign-in timed out.",
                               "port_busy": "Google sign-in could not start; the local port is busy."}[e.code]) from None
        return await self._finish_code_exchange(
            pid,
            client_id,
            client_secret,
            service,
            scopes,
            code,
            uri["v"],
            pkce.verifier,
            hd,
        )

    async def _store_grant(self, pid: str, tok, info: dict, service: str | None, requested: tuple[str, ...]) -> None:
        """Save an isolated per-service grant (or identity-only grant when ``service`` is None)."""
        async with self._lock(pid):
            email = str(info.get("email") or "").strip()
            now = datetime.now().astimezone().isoformat(timespec="seconds")
            if service is not None:
                try:
                    old_svc = self.store.load_service(pid, service)
                except TokenStoreError:
                    old_svc = None
                old_email = old_svc.email.strip() if old_svc and old_svc.email else ""
                if oauth.missing_scopes(tok.scopes, requested):
                    if old_svc is None or tok.refresh_token != old_svc.refresh_token:
                        await self._revoke_quietly(tok.refresh_token)
                    raise GoogleError(f"Google did not grant {oauth.SERVICE_LABELS[service]}.")
                if (old_svc is not None and old_email and email
                        and old_email.casefold() != email.casefold() and old_svc.refresh_token != tok.refresh_token):
                    await self._revoke_quietly(old_svc.refresh_token)
                kept_email = email or old_email
                connected_at = old_svc.connected_at if old_svc and old_svc.connected_at else now
                acct = StoredAccount(tok.refresh_token, kept_email, oauth.union_scopes(tok.scopes), connected_at, ())
                try:
                    self.store.save_service(pid, service, acct)
                except TokenStoreError:
                    raise GoogleError("The Google sign-in could not be saved.") from None
                self._access[(pid, service)] = (tok.access_token, tok.expires_at)
                return

            try:
                old = self.store.load(pid)
            except TokenStoreError:
                old = None
            old_email = old.email.strip() if old and old.email else ""
            if (old is not None and old_email and email
                    and old_email.casefold() != email.casefold() and old.refresh_token != tok.refresh_token):
                await self._revoke_quietly(old.refresh_token)
            kept_email = email or old_email
            connected_at = now if old is None or not old.connected_at else old.connected_at
            scopes = oauth.union_scopes(tok.scopes)
            try:
                self.store.save(pid, StoredAccount(tok.refresh_token, kept_email, scopes, connected_at, ()))
            except TokenStoreError:
                raise GoogleError("The Google sign-in could not be saved.") from None
            self._access[(pid, "")] = (tok.access_token, tok.expires_at)

    async def disable(self, pid: str, svc: str) -> None:
        """Turn one app off and genuinely revoke its isolated token when present."""
        if svc not in oauth.SERVICE_SCOPES:
            raise GoogleError("That Google app is not available.")
        self.store.path(pid)
        if not await self._allowed(pid, "disconnect"):
            raise GoogleError("Disconnecting Google was not allowed.")
        async with self._lock(pid):
            svc_acct = self._service_account(pid, svc)
            if svc_acct is not None:
                await self._revoke_quietly(svc_acct.refresh_token)
                self.store.delete_service(pid, svc)
                self._access.pop((pid, svc), None)
                return
            try:
                acct = self.store.load(pid)
            except TokenStoreError:
                raise GoogleError("Google sign-in cannot be read; connect Google again.") from None
            if acct is None:
                return
            disabled = tuple(dict.fromkeys((*acct.disabled, svc)))
            still = [name for name, needed in oauth.SERVICE_SCOPES.items()
                     if name not in disabled and not oauth.missing_scopes(acct.scopes, needed)]
            if still:
                try:
                    self.store.save(pid, StoredAccount(acct.refresh_token, acct.email, acct.scopes,
                                                       acct.connected_at, disabled))
                except TokenStoreError:
                    raise GoogleError("The Google sign-in could not be saved.") from None
                return
            await self._drop_account(pid)

    async def enable(self, pid: str, svc: str) -> None:
        """Turn a granted app back on. This does not open Google."""
        if svc not in oauth.SERVICE_SCOPES:
            raise GoogleError("That Google app is not available.")
        self.store.path(pid)
        async with self._lock(pid):
            try:
                acct = self.store.load(pid)
            except TokenStoreError:
                raise GoogleError("Google sign-in cannot be read; connect Google again.") from None
            if acct is None or svc not in acct.disabled:
                return
            if oauth.missing_scopes(acct.scopes, oauth.SERVICE_SCOPES[svc]):
                return
            disabled = tuple(name for name in acct.disabled if name != svc)
            try:
                self.store.save(pid, StoredAccount(acct.refresh_token, acct.email, acct.scopes,
                                                   acct.connected_at, disabled))
            except TokenStoreError:
                raise GoogleError("The Google sign-in could not be saved.") from None

    async def disconnect(self, pid: str) -> None:
        self.store.path(pid)
        if not await self._allowed(pid, "disconnect"):
            raise GoogleError("Disconnecting Google was not allowed.")
        async with self._lock(pid):
            await self._drop_account(pid)

    async def _drop_account(self, pid: str) -> None:
        """Revoke and delete every token (per-app and legacy) for ``pid``. Caller holds lock and gate."""
        for svc in self.store.list_services(pid):
            sa = self._service_account(pid, svc)
            if sa is not None:
                await self._revoke_quietly(sa.refresh_token)
            self.store.delete_service(pid, svc)
        try:
            acct = self.store.load(pid)
        except TokenStoreError:
            acct = None
        if acct is not None:
            await self._revoke_quietly(acct.refresh_token)
        self.store.delete(pid)
        for key in [k for k in self._access if k[0] == pid]:
            self._access.pop(key, None)
        for hook in self.on_disconnect:
            try:
                r = hook(pid)
                if inspect.isawaitable(r):
                    await r
            except Exception:                                  # noqa: BLE001
                log.warning("google disconnect hook failed", exc_info=False)
        log.info("google disconnected for profile %s", pid)

    async def _refresh_slot(self, pid: str, svc: str | None, acct: StoredAccount) -> str:
        cache_key = (pid, svc or "")
        cached = self._access.get(cache_key)
        if cached and cached[1] - time.time() > REFRESH_MARGIN_S:
            return cached[0]
        client_id, client_secret = self._client()
        try:
            tok = await oauth.refresh(self._http, client_id=client_id, client_secret=client_secret,
                                      refresh_token=acct.refresh_token)
        except oauth.OAuthError as e:
            log.warning("google refresh failed (%s): %s", svc or "legacy", e.code)
            if e.code == "invalid_grant":
                if svc:
                    self.store.delete_service(pid, svc)
                else:
                    self.store.delete(pid)
                self._access.pop(cache_key, None)
                raise GoogleNotConnected("Google sign-in expired; connect Google again.") from None
            raise GoogleError("Google is unreachable right now.") from None
        if tok.refresh_token != acct.refresh_token:
            updated = StoredAccount(tok.refresh_token, acct.email, acct.scopes, acct.connected_at, acct.disabled)
            if svc:
                self.store.save_service(pid, svc, updated)
            else:
                self.store.save(pid, updated)
        self._access[cache_key] = (tok.access_token, tok.expires_at)
        return tok.access_token

    async def access_token(self, pid: str, service: str | None = None) -> str:
        async with self._lock(pid):
            if service:
                try:
                    svc_acct = self.store.load_service(pid, service)
                except TokenStoreError:
                    raise GoogleError("Google sign-in cannot be read; connect Google again.") from None
                if svc_acct is not None:
                    return await self._refresh_slot(pid, service, svc_acct)
                # Legacy monolithic fallback only when the app is explicitly granted and enabled on {pid}.tok.
                try:
                    legacy = self.store.load(pid)
                except TokenStoreError:
                    raise GoogleError("Google sign-in cannot be read; connect Google again.") from None
                needed = oauth.SERVICE_SCOPES.get(service, ())
                if legacy is not None and service not in legacy.disabled and not oauth.missing_scopes(legacy.scopes, needed):
                    return await self._refresh_slot(pid, None, legacy)
                label = oauth.SERVICE_LABELS.get(service, service.capitalize())
                raise GoogleNotConnected(f"{label} is not connected; connect it in Apps.")
            try:
                acct = self.store.load(pid)
            except TokenStoreError:
                raise GoogleError("Google sign-in cannot be read; connect Google again.") from None
            if acct is not None:
                return await self._refresh_slot(pid, None, acct)
            for fallback_svc in self.store.list_services(pid):
                sa = self._service_account(pid, fallback_svc)
                if sa is not None:
                    return await self._refresh_slot(pid, fallback_svc, sa)
            raise GoogleNotConnected("Google is not connected.")

    def open_url(self, url: str) -> bool:
        """Open an https address in the system browser, the way the sign-in page is opened."""
        if not url.startswith("https://"):
            return False
        return bool(self._open_url(url))

    def invalidate_access(self, pid: str, service: str | None = None) -> None:
        """Forget cached access token(s) so the next ``access_token`` refreshes them (on 401)."""
        if service:
            self._access.pop((pid, service), None)
            self._access.pop((pid, ""), None)
        else:
            for key in [k for k in self._access if k[0] == pid]:
                self._access.pop(key, None)

    async def _revoke_quietly(self, token: str) -> None:
        if self._http is None:
            return
        try:
            await oauth.revoke(self._http, token)
        except oauth.OAuthError as e:
            log.warning("google revoke failed: %s", e.code)
