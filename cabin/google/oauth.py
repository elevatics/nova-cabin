"""Google OAuth 2.0 protocol for an installed app: PKCE (S256), code exchange, refresh, revoke and userinfo.

Pure functions over an ``httpx.AsyncClient``. Authorization codes, verifiers, tokens and the client secret never
appear in a log line, an exception message or a ``repr``; an ``OAuthError`` carries Google's error code only.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import secrets
import shlex
import shutil
import subprocess
import time
import webbrowser
from dataclasses import dataclass, field
from urllib.parse import urlencode

import httpx

log = logging.getLogger("google.oauth")

AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
TOKEN_URL = "https://oauth2.googleapis.com/token"
REVOKE_URL = "https://oauth2.googleapis.com/revoke"
USERINFO_URL = "https://openidconnect.googleapis.com/v1/userinfo"

_API = "https://www.googleapis.com/auth/"
DEFAULT_SCOPES: tuple[str, ...] = (
    "openid",
    _API + "userinfo.email",
    _API + "drive.file",
    _API + "documents",
    _API + "gmail.compose",
    _API + "calendar.events",
)
# Google may report a scope under its short name.
_ALIASES = {"email": _API + "userinfo.email", "profile": _API + "userinfo.profile"}

# Identity only. Each app's scopes are requested on their own connect.
BASE_SCOPES: tuple[str, ...] = ("openid", "email")
SERVICE_SCOPES: dict[str, tuple[str, ...]] = {
    "gmail": (_API + "gmail.readonly", _API + "gmail.compose"),
    "drive": (_API + "drive.file", _API + "drive.readonly"),
    "calendar": (
        _API + "calendar.calendarlist.readonly",
        _API + "calendar.events.freebusy",
        _API + "calendar.events.readonly",
        _API + "calendar.events",
    ),
    "tasks": (_API + "tasks",),
    "contacts": (_API + "contacts.readonly", _API + "contacts.other.readonly"),
    "slides": (_API + "presentations.readonly",),
    "chat": (_API + "chat.messages.readonly", _API + "chat.spaces.readonly"),
    "docs": (_API + "documents.readonly", _API + "documents"),
    "sheets": (_API + "spreadsheets.readonly",),
}
SERVICE_LABELS: dict[str, str] = {
    "gmail": "Gmail", "drive": "Drive", "calendar": "Calendar", "tasks": "Tasks",
    "contacts": "Contacts", "slides": "Slides", "chat": "Chat", "docs": "Docs", "sheets": "Sheets",
}
# An older token may hold the broader scope. That still covers the read-only scope requested now.
_COVERS = {
    _API + "documents.readonly": _API + "documents",
    _API + "spreadsheets.readonly": _API + "spreadsheets",
    _API + "presentations.readonly": _API + "presentations",
    _API + "chat.messages.readonly": _API + "chat.messages",
}
READ_SCOPES: dict[str, tuple[str, ...]] = {
    "gmail": (_API + "gmail.readonly",),
    "drive": (_API + "drive.readonly",),
    "calendar": (
        _API + "calendar.calendarlist.readonly",
        _API + "calendar.events.freebusy",
        _API + "calendar.events.readonly",
    ),
    "tasks": (_API + "tasks.readonly",),
    "contacts": (_API + "contacts.readonly", _API + "contacts.other.readonly"),
    "slides": (_API + "presentations.readonly",),
    "chat": (_API + "chat.messages.readonly", _API + "chat.spaces.readonly"),
    "docs": (_API + "documents.readonly",),
    "sheets": (_API + "spreadsheets.readonly",),
}


class OAuthError(RuntimeError):
    """A failed Google call. ``code`` is Google's error code, ``http_<status>`` or ``network``; never a body."""

    def __init__(self, code: str) -> None:
        super().__init__(f"Google sign-in failed ({code})")
        self.code = code


def parse_scopes(raw: str | None) -> tuple[str, ...]:
    """The configured scopes (space separated), or the default list when none are configured."""
    items = tuple((raw or "").split())
    return items or DEFAULT_SCOPES


@dataclass(frozen=True)
class Pkce:
    verifier: str = field(repr=False)
    challenge: str
    state: str = field(repr=False)

    def __repr__(self) -> str:
        return "Pkce(verifier=***, state=***)"


def challenge_for(verifier: str) -> str:
    digest = hashlib.sha256(verifier.encode("ascii")).digest()
    return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")


def new_pkce() -> Pkce:
    verifier = secrets.token_urlsafe(48)[:64]
    return Pkce(verifier, challenge_for(verifier), secrets.token_urlsafe(32))


@dataclass
class TokenSet:
    access_token: str = field(repr=False)
    refresh_token: str = field(repr=False)
    expires_at: float
    scopes: tuple[str, ...]

    def __repr__(self) -> str:
        return f"TokenSet(access_token=***, refresh_token=***, expires_at={self.expires_at:.0f}, scopes={len(self.scopes)})"


def auth_url(client_id: str, redirect_uri: str, pkce: Pkce, scopes: tuple[str, ...] = DEFAULT_SCOPES, *,
             include_granted: bool = False, hd: str = "") -> str:
    q = {
        "client_id": client_id,
        "redirect_uri": redirect_uri,
        "response_type": "code",
        "scope": " ".join(scopes),
        "access_type": "offline",
        "prompt": "consent",
        "include_granted_scopes": "true" if include_granted else "false",
        "code_challenge": pkce.challenge,
        "code_challenge_method": "S256",
        "state": pkce.state,
    }
    if hd:
        q["hd"] = hd
    return f"{AUTH_URL}?{urlencode(q)}"


async def _post(http: httpx.AsyncClient, url: str, data: dict) -> httpx.Response:
    try:
        return await http.post(url, data=data, headers={"Accept": "application/json"})
    except httpx.HTTPError:
        raise OAuthError("network") from None


def _error_code(r: httpx.Response) -> str:
    try:
        err = r.json().get("error")
        if isinstance(err, str) and err.replace("_", "").isalnum() and len(err) <= 64:
            return err
    except (ValueError, AttributeError):
        pass
    return f"http_{r.status_code}"


def _tokens(body: dict, old_refresh: str = "") -> TokenSet:
    try:
        access = str(body["access_token"])
        expires = float(body.get("expires_in", 3600))
    except (KeyError, TypeError, ValueError):
        raise OAuthError("bad_response") from None
    refresh_token = str(body.get("refresh_token") or old_refresh)
    return TokenSet(access, refresh_token, time.time() + expires, tuple(str(body.get("scope", "")).split()))


async def exchange_code(http: httpx.AsyncClient, *, client_id: str, client_secret: str, code: str,
                        redirect_uri: str, verifier: str, old_refresh: str = "") -> TokenSet:
    r = await _post(http, TOKEN_URL, {
        "grant_type": "authorization_code", "code": code, "redirect_uri": redirect_uri,
        "client_id": client_id, "client_secret": client_secret, "code_verifier": verifier})
    if r.status_code != 200:
        raise OAuthError(_error_code(r))
    try:
        body = r.json()
    except ValueError:
        raise OAuthError("bad_response") from None
    tok = _tokens(body, old_refresh)
    if not tok.refresh_token:
        raise OAuthError("no_refresh_token")
    return tok


async def refresh(http: httpx.AsyncClient, *, client_id: str, client_secret: str, refresh_token: str) -> TokenSet:
    r = await _post(http, TOKEN_URL, {
        "grant_type": "refresh_token", "refresh_token": refresh_token,
        "client_id": client_id, "client_secret": client_secret})
    if r.status_code != 200:
        raise OAuthError(_error_code(r))
    try:
        body = r.json()
    except ValueError:
        raise OAuthError("bad_response") from None
    return _tokens(body, refresh_token)


async def revoke(http: httpx.AsyncClient, token: str) -> bool:
    """True when Google revoked the token; False when it was already invalid (400)."""
    r = await _post(http, REVOKE_URL, {"token": token})
    if r.status_code == 200:
        return True
    if r.status_code == 400:
        return False
    raise OAuthError(_error_code(r))


async def userinfo(http: httpx.AsyncClient, access_token: str) -> dict:
    try:
        r = await http.get(USERINFO_URL, headers={"Authorization": f"Bearer {access_token}"})
    except httpx.HTTPError:
        raise OAuthError("network") from None
    if r.status_code != 200:
        raise OAuthError(_error_code(r))
    try:
        body = r.json()
    except ValueError:
        raise OAuthError("bad_response") from None
    return {"email": str(body.get("email", "")), "hd": str(body.get("hd", ""))}


def _norm(scope: str) -> str:
    return _ALIASES.get(scope, scope)


def identity_scopes() -> tuple[str, ...]:
    """Minimal identity scopes only — never grants access to any Workspace MCP app."""
    return BASE_SCOPES


def scopes_for(service: str | None) -> tuple[str, ...]:
    """Base scopes plus one app, or identity-only when ``service`` is None."""
    if service is None:
        return BASE_SCOPES
    if service not in SERVICE_SCOPES:
        raise KeyError(service)
    return tuple(dict.fromkeys([*BASE_SCOPES, *SERVICE_SCOPES[service]]))


def union_scopes(*groups: tuple[str, ...]) -> tuple[str, ...]:
    """Scopes from every group, short names replaced by their canonical URL, first occurrence kept."""
    out: list[str] = []
    seen: set[str] = set()
    for group in groups:
        for scope in group:
            name = _norm(scope)
            if name not in seen:
                seen.add(name)
                out.append(name)
    return tuple(out)


def has_scope(granted: tuple[str, ...], scope: str) -> bool:
    """True when ``scope`` is granted, or an older broader scope that covers it is."""
    have = {_norm(s) for s in granted}
    name = _norm(scope)
    return name in have or _COVERS.get(name, "") in have


def missing_scopes(granted: tuple[str, ...], required: tuple[str, ...] = DEFAULT_SCOPES) -> list[str]:
    return [s for s in required if not has_scope(granted, s)]


def open_oauth_browser(url: str, browser: str = "") -> bool:
    """Open ``url`` using ``OAUTH_BROWSER`` (none/off/false/0 skips; name or CLI cmd; else Qt/system default)."""
    choice = (browser or "").strip()
    low = choice.lower()
    if low in ("none", "off", "false", "0"):
        return False
    if choice:
        try:
            parts = shlex.split(choice)
        except ValueError:
            parts = [choice]
        if len(parts) == 1:
            try:
                ctrl = webbrowser.get(parts[0])
                if ctrl.open(url):
                    return True
            except webbrowser.Error:
                pass
        exe = shutil.which(parts[0]) if parts else None
        if exe:
            try:
                subprocess.Popen(
                    [exe, *parts[1:], url],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                return True
            except OSError:
                log.debug("failed to launch OAUTH_BROWSER=%s", parts[0], exc_info=True)
    try:
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices, QGuiApplication

        if QGuiApplication.instance() is not None:
            return bool(QDesktopServices.openUrl(QUrl(url)))
    except ImportError:
        pass
    return bool(webbrowser.open(url))


@dataclass(frozen=True)
class RelaySession:
    """Ephemeral QR sign-in relay session created by ``GOOGLE_OAUTH_RELAY_URL``."""

    session_id: str
    poll_secret: str = field(repr=False)
    qr_url: str
    callback_url: str


async def create_relay_session(
    http: httpx.AsyncClient,
    relay_url: str,
    *,
    auth_url: str,
    app_label: str,
) -> RelaySession:
    """Create a QR relay session via ``POST {relay_url}/api/session``."""
    base = (relay_url or "").strip().rstrip("/")
    if not base:
        raise ValueError("relay_url cannot be empty")
    try:
        resp = await http.post(
            f"{base}/api/session",
            json={"auth_url": auth_url, "app_label": app_label},
            headers={"Accept": "application/json"},
            timeout=10.0,
        )
    except httpx.HTTPError:
        raise OAuthError("network") from None
    if resp.status_code >= 400:
        raise OAuthError(_error_code(resp))
    try:
        body = resp.json()
    except ValueError:
        raise OAuthError("bad_response") from None
    if not isinstance(body, dict):
        raise OAuthError("bad_response")
    sid = str(body.get("session_id") or "").strip()
    secret = str(body.get("poll_secret") or "").strip()
    qr = str(body.get("qr_url") or "").strip()
    cb = str(body.get("callback_url") or "").strip()
    if not (sid and secret and qr and cb):
        raise OAuthError("bad_response")
    return RelaySession(session_id=sid, poll_secret=secret, qr_url=qr, callback_url=cb)


async def poll_relay_session(
    http: httpx.AsyncClient,
    relay_url: str,
    *,
    session_id: str,
    poll_secret: str,
    expected_state: str = "",
    interval_s: float = 1.5,
    timeout_s: float = 300.0,
) -> str:
    """Poll ``GET {relay_url}/api/poll/{session_id}`` until Google delivers a 1-time auth ``code``."""
    base = (relay_url or "").strip().rstrip("/")
    poll_url = f"{base}/api/poll/{session_id}"
    headers = {"Authorization": f"Bearer {poll_secret}", "Accept": "application/json"}
    deadline = time.monotonic() + max(1.0, float(timeout_s))

    while True:
        try:
            resp = await http.get(poll_url, headers=headers, timeout=10.0)
        except httpx.HTTPError:
            raise OAuthError("network") from None

        if resp.status_code in (404, 410):
            raise OAuthError("timeout")
        if resp.status_code in (401, 403):
            raise OAuthError(f"http_{resp.status_code}")
        if resp.status_code == 202:
            if time.monotonic() >= deadline:
                raise OAuthError("timeout")
            await asyncio.sleep(interval_s)
            continue
        if resp.status_code >= 400:
            raise OAuthError(_error_code(resp))

        try:
            body = resp.json() if resp.content else {}
        except ValueError:
            raise OAuthError("bad_response") from None
        if not isinstance(body, dict):
            raise OAuthError("bad_response")

        status = str(body.get("status") or "").strip().lower()
        code = str(body.get("code") or "").strip()
        if code:
            got_state = str(body.get("state") or "").strip()
            if expected_state and got_state and got_state != expected_state:
                raise OAuthError("state_mismatch")
            return code
        if status in ("denied", "cancelled", "canceled"):
            raise OAuthError("denied")
        if status == "expired":
            raise OAuthError("timeout")
        if body.get("error"):
            err = str(body["error"]).strip().lower()
            raise OAuthError("denied" if "denied" in err else "bad_response")
        if time.monotonic() >= deadline:
            raise OAuthError("timeout")
        await asyncio.sleep(interval_s)
