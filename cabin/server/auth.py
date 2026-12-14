"""Short-lived signed connect tokens.

    n1.<base64url(JSON claims)>.<base64url(HMAC-SHA256 over "n1." + claims)>

The claims are ``sub`` (who the client is called), ``iat``, ``exp`` and ``jti``. The secret never leaves this
module's callers; a token that fails any check is refused with a reason code and nothing about the secret.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import ipaddress
import json
import secrets
import time
from dataclasses import dataclass

VERSION = "n1"
MIN_SECRET_CHARS = 32
MAX_TTL_S = 3600.0
DEFAULT_TTL_S = 300.0
CLOCK_SKEW_S = 5.0


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class AuthError(Exception):
    """A token was refused; ``reason`` is a short code, never the token or the secret."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Claims:
    sub: str
    iat: float
    exp: float
    jti: str


def secret_problem(secret: str) -> str:
    """Why ``secret`` is unusable, or an empty string when it is fine."""
    if not secret:
        return "SESSION_TOKEN_SECRET is not set"
    if len(secret) < MIN_SECRET_CHARS:
        return f"SESSION_TOKEN_SECRET must be at least {MIN_SECRET_CHARS} characters"
    return ""


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _sign(secret: str, body: str) -> bytes:
    return hmac.new(secret.encode("utf-8"), f"{VERSION}.{body}".encode("ascii"), hashlib.sha256).digest()


def mint_token(secret: str, *, subject: str = "client", ttl_s: float = DEFAULT_TTL_S, now: float | None = None) -> str:
    problem = secret_problem(secret)
    if problem:
        raise ValueError(problem)
    if not 0 < ttl_s <= MAX_TTL_S:
        raise ValueError(f"ttl must be between 0 and {MAX_TTL_S:.0f} seconds")
    issued = time.time() if now is None else now
    claims = {"sub": subject[:64] or "client", "iat": issued, "exp": issued + ttl_s, "jti": secrets.token_hex(8)}
    body = _b64(json.dumps(claims, separators=(",", ":")).encode("utf-8"))
    return f"{VERSION}.{body}.{_b64(_sign(secret, body))}"


def verify_token(secret: str, token: str, *, now: float | None = None) -> Claims:
    """The claims of a valid token; ``AuthError`` otherwise."""
    if secret_problem(secret):
        raise AuthError("server_not_configured")
    parts = (token or "").strip().split(".")
    if len(parts) != 3 or parts[0] != VERSION:
        raise AuthError("malformed")
    _, body, sig = parts
    try:
        given = _unb64(sig)
    except (ValueError, TypeError):
        raise AuthError("malformed") from None
    if not hmac.compare_digest(given, _sign(secret, body)):
        raise AuthError("bad_signature")
    try:
        raw = json.loads(_unb64(body))
        claims = Claims(sub=str(raw["sub"]), iat=float(raw["iat"]), exp=float(raw["exp"]), jti=str(raw["jti"]))
    except (ValueError, KeyError, TypeError):
        raise AuthError("malformed") from None
    current = time.time() if now is None else now
    if current >= claims.exp:
        raise AuthError("expired")
    if claims.iat > current + CLOCK_SKEW_S or claims.exp - claims.iat > MAX_TTL_S:
        raise AuthError("malformed")
    return claims


def bearer(header: str | None) -> str:
    """The token of an ``Authorization: Bearer <token>`` header, else an empty string."""
    scheme, _, value = (header or "").partition(" ")
    return value.strip() if scheme.lower() == "bearer" else ""


__all__ = ["AuthError", "Claims", "bearer", "mint_token", "secret_problem", "verify_token"]
