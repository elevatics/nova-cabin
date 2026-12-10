"""Connections & Peripherals controller backing the Driver Sheet Models/Connections panel."""
from __future__ import annotations

import asyncio
import logging
import ssl
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import httpx

from ..peripherals.certs import fetch_server_cert_pem, trust_cert_pem
from ..peripherals.client import PeripheralClient, PeripheralConfig

log = logging.getLogger("driver.connections")


def _looks_like_ssl_verify_error(exc: BaseException) -> bool:
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, ssl.SSLError):
            return True
        msg = str(cur).lower()
        if "certificate_verify_failed" in msg or "ssl" in msg or "cert" in msg:
            return True
        cur = getattr(cur, "__cause__", None) or getattr(cur, "__context__", None)
    return False


class ConnectionsTab:
    """Async health probes, Pi TLS cert trust flow, and inline ``nova doctor`` runner."""

    def __init__(
        self,
        engine,
        *,
        on_change: Callable[[], None] | None = None,
        probe_ollama_fn: Callable[[], Awaitable[dict[str, Any]]] | None = None,
        probe_stt_fn: Callable[[], Awaitable[dict[str, Any]]] | None = None,
        probe_peripheral_fn: Callable[[], Awaitable[dict[str, Any]]] | None = None,
        fetch_cert_fn: Callable[[str], tuple[str, str]] | None = None,
        trust_cert_fn: Callable[[str], Path] | None = None,
        run_doctor_fn: Callable[[], list[Any]] | None = None,
    ) -> None:
        self.engine = engine
        self._on_change = on_change or (lambda: None)
        self._probe_ollama_fn = probe_ollama_fn
        self._probe_stt_fn = probe_stt_fn
        self._probe_peripheral_fn = probe_peripheral_fn
        self._fetch_cert_fn = fetch_cert_fn or fetch_server_cert_pem
        self._trust_cert_fn = trust_cert_fn or trust_cert_pem
        self._run_doctor_fn = run_doctor_fn

        self._busy = False
        self._error = ""
        self._pending_pem = ""
        self._ollama: dict[str, Any] = {"state": "warn", "detail": "Not checked", "loaded_models": []}
        self._stt: dict[str, Any] = {"state": "warn", "detail": "Not checked", "model": ""}
        self._peripheral: dict[str, Any] = self._initial_peripheral_state()
        self._doctor_checks: list[dict[str, str]] = []
        self._doctor_summary = ""

    def _cfg(self):
        return getattr(self.engine, "cfg", None)

    def _initial_peripheral_state(self) -> dict[str, Any]:
        cfg = self._cfg()
        if cfg is None or not hasattr(cfg, "get"):
            return {
                "state": "warn",
                "detail": "Unavailable",
                "url": "",
                "mode": "local",
                "audio_mode": "local",
                "tls_status": "none",
                "pending_fingerprint": "",
                "ca_bundle": "",
                "devices": {"gps": "local", "faceid": "local", "camera": "local", "audio": "local"},
            }
        pcfg = PeripheralConfig.from_settings(cfg)
        return {
            "state": "ok" if pcfg.mode == "local" else "warn",
            "detail": "Local USB peripherals" if pcfg.mode == "local" else (pcfg.url or "PERIPHERAL_URL unset"),
            "url": pcfg.url,
            "mode": pcfg.mode,
            "audio_mode": pcfg.audio_mode,
            "tls_status": "none",
            "pending_fingerprint": "",
            "ca_bundle": pcfg.tls_ca,
            "devices": {
                "gps": "remote" if pcfg.use_remote_gps() else "local",
                "faceid": "remote" if pcfg.use_remote_faceid() else "local",
                "camera": "remote" if pcfg.use_remote_camera() else "local",
                "audio": "remote" if pcfg.use_remote_audio() else "local",
            },
        }

    def handlers(self) -> dict[str, Any]:
        return {
            "driver_conn_refresh": self._handle_refresh,
            "driver_conn_test": self._handle_test,
            "driver_conn_trust_cert": self._handle_trust_cert,
            "driver_conn_doctor": self._handle_doctor,
        }

    def state(self) -> dict[str, Any]:
        return {
            "busy": self._busy,
            "error": self._error,
            "ollama": dict(self._ollama),
            "stt": dict(self._stt),
            "peripheral": dict(self._peripheral),
            "doctor_summary": self._doctor_summary,
            "doctor_checks": list(self._doctor_checks),
        }

    async def _default_probe_ollama(self) -> dict[str, Any]:
        cfg = self._cfg()
        if cfg is None or not hasattr(cfg, "get"):
            return {"state": "warn", "detail": "No config", "loaded_models": []}
        prov = cfg.get("LLM_PROVIDER", "openrouter").strip().lower()
        if prov != "ollama":
            return {"state": "ok", "detail": f"Provider: {prov}", "loaded_models": []}
        base = cfg.ollama_base_url() if hasattr(cfg, "ollama_base_url") else "http://127.0.0.1:11434"
        try:
            async with httpx.AsyncClient(timeout=2.0) as client:
                r_tags = await client.get(f"{base}/api/tags")
                r_tags.raise_for_status()
                n_tags = len((r_tags.json() or {}).get("models") or [])
                loaded: list[str] = []
                try:
                    r_ps = await client.get(f"{base}/api/ps")
                    if r_ps.status_code == 200:
                        loaded = [
                            str(m.get("name") or "")
                            for m in ((r_ps.json() or {}).get("models") or [])
                            if isinstance(m, dict) and m.get("name")
                        ]
                except Exception:
                    log.debug("ollama /api/ps probe failed", exc_info=True)
            return {
                "state": "ok",
                "detail": f"{n_tags} installed · {len(loaded)} loaded",
                "loaded_models": loaded,
            }
        except Exception as exc:  # noqa: BLE001
            return {"state": "err", "detail": f"Unreachable ({type(exc).__name__})", "loaded_models": []}

    async def _default_probe_stt(self) -> dict[str, Any]:
        cfg = self._cfg()
        if cfg is None or not hasattr(cfg, "get"):
            return {"state": "warn", "detail": "No config", "model": ""}
        prov = cfg.get("STT_PROVIDER", "auto").strip().lower() or "auto"
        url = cfg.get("CUDA_STT_URL", "").strip().rstrip("/")
        if url:
            try:
                async with httpx.AsyncClient(timeout=2.0) as client:
                    r = await client.get(f"{url}/healthz")
                    r.raise_for_status()
                    data = r.json() if r.content else {}
                return {"state": "ok", "detail": f"{prov} @ {url}", "model": str(data.get("default_model") or prov)}
            except Exception as exc:  # noqa: BLE001
                return {"state": "err", "detail": f"{url} unreachable ({type(exc).__name__})", "model": prov}
        if prov in ("cuda_cohere", "cuda_nemotron"):
            return {"state": "ok", "detail": f"{prov} (in-process CUDA)", "model": prov}
        return {"state": "ok", "detail": f"Provider: {prov}", "model": prov}

    async def _default_probe_peripheral(self) -> dict[str, Any]:
        cfg = self._cfg()
        if cfg is None or not hasattr(cfg, "get"):
            return self._initial_peripheral_state()
        pcfg = PeripheralConfig.from_settings(cfg)
        base = self._initial_peripheral_state()
        if not pcfg.url:
            return base
        try:
            pc = PeripheralClient(pcfg.url, pcfg.secret, tls_ca=pcfg.tls_ca or None)
            data = await pc.status()
            self._pending_pem = ""
            devs = {}
            for k in ("gps", "faceid", "camera", "audio"):
                sub = data.get(k)
                if isinstance(sub, dict):
                    devs[k] = "ok" if sub.get("available") else "degraded"
                else:
                    devs[k] = "unknown"
            tls_st = "trusted" if pcfg.url.startswith("https://") else "loopback"
            return {
                **base,
                "state": "ok",
                "detail": f"Connected ({pcfg.url})",
                "tls_status": tls_st,
                "pending_fingerprint": "",
                "devices": devs,
            }
        except Exception as exc:  # noqa: BLE001
            if pcfg.url.startswith("https://") and _looks_like_ssl_verify_error(exc):
                try:
                    pem, fp = await asyncio.to_thread(self._fetch_cert_fn, pcfg.url)
                    self._pending_pem = pem
                    return {
                        **base,
                        "state": "warn",
                        "detail": "Untrusted Pi TLS certificate",
                        "tls_status": "untrusted",
                        "pending_fingerprint": fp,
                    }
                except Exception as cert_exc:  # noqa: BLE001
                    return {
                        **base,
                        "state": "err",
                        "detail": f"TLS handshake failed ({type(cert_exc).__name__})",
                        "tls_status": "error",
                    }
            return {
                **base,
                "state": "err",
                "detail": f"Unreachable ({type(exc).__name__})",
                "tls_status": "error" if pcfg.url.startswith("https://") else "loopback",
            }

    async def refresh(self) -> dict[str, Any]:
        self._busy = True
        self._error = ""
        try:
            ol_coro = self._probe_ollama_fn() if self._probe_ollama_fn else self._default_probe_ollama()
            st_coro = self._probe_stt_fn() if self._probe_stt_fn else self._default_probe_stt()
            pr_coro = self._probe_peripheral_fn() if self._probe_peripheral_fn else self._default_probe_peripheral()
            ol, st, pr = await asyncio.gather(ol_coro, st_coro, pr_coro, return_exceptions=True)
            if isinstance(ol, dict):
                self._ollama = ol
            if isinstance(st, dict):
                self._stt = st
            if isinstance(pr, dict):
                self._peripheral = pr
        except Exception as exc:  # noqa: BLE001
            self._error = str(exc) or type(exc).__name__
        finally:
            self._busy = False
        return self.state()

    async def _handle_refresh(self, _payload: dict | None = None) -> None:
        await self.refresh()
        self._on_change()

    async def _handle_test(self, payload: dict | None = None) -> None:
        cfg = self._cfg()
        url = str((payload or {}).get("url") or "").strip().rstrip("/")
        if cfg is not None and hasattr(cfg, "set") and "url" in (payload or {}):
            cfg.set("PERIPHERAL_URL", url or None)
            if url and cfg.get("PERIPHERAL_MODE", "local").lower() == "local":
                cfg.set("PERIPHERAL_MODE", "remote")
        await self.refresh()
        self._on_change()

    async def _handle_trust_cert(self, _payload: dict | None = None) -> None:
        cfg = self._cfg()
        url = (cfg.get("PERIPHERAL_URL", "").strip() if cfg is not None and hasattr(cfg, "get") else "") or self._peripheral.get("url", "")
        pem = self._pending_pem
        if not pem and url:
            try:
                pem, fp = await asyncio.to_thread(self._fetch_cert_fn, url)
                self._peripheral["pending_fingerprint"] = fp
            except Exception as exc:  # noqa: BLE001
                self._error = f"Could not fetch Pi cert: {exc}"
                self._on_change()
                return
        if not pem:
            self._error = "No pending Pi TLS certificate to trust"
            self._on_change()
            return
        try:
            bundle = await asyncio.to_thread(self._trust_cert_fn, pem)
            if cfg is not None and hasattr(cfg, "set"):
                cfg.set("PERIPHERAL_TLS_CA", str(bundle))
            self._pending_pem = ""
            self._peripheral["ca_bundle"] = str(bundle)
            self._peripheral["pending_fingerprint"] = ""
            await self.refresh()
        except Exception as exc:  # noqa: BLE001
            self._error = f"Trust cert failed: {exc}"
        self._on_change()

    async def _handle_doctor(self, _payload: dict | None = None) -> None:
        self._busy = True
        self._on_change()
        try:
            if self._run_doctor_fn is not None:
                checks = await asyncio.to_thread(self._run_doctor_fn)
            else:
                from scripts import doctor

                ctx = doctor.Ctx(settings=self._cfg()) if self._cfg() is not None else doctor.Ctx()
                checks = await asyncio.to_thread(doctor.report, ctx)
            rows = [
                {
                    "name": str(getattr(c, "name", "")),
                    "state": str(getattr(c, "state", "ok")),
                    "detail": str(getattr(c, "detail", "")),
                    "fix": str(getattr(c, "fix", "")),
                }
                for c in (checks or [])
            ]
            ok_n = sum(1 for r in rows if r["state"] == "ok")
            deg_n = sum(1 for r in rows if r["state"] == "degraded")
            mis_n = sum(1 for r in rows if r["state"] == "missing")
            self._doctor_checks = rows
            self._doctor_summary = f"{ok_n} ok · {deg_n} degraded · {mis_n} missing"
            self._error = ""
        except Exception as exc:  # noqa: BLE001
            self._error = f"Doctor failed: {exc}"
        finally:
            self._busy = False
        self._on_change()
