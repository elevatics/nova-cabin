"""The Pi's part of `nova logs --export`: pull the Pi's own export over ssh and add its journal and checks."""
from __future__ import annotations

import dataclasses
import re
import shlex
import time
import zipfile
from pathlib import Path

from cabin.pihost.profile import PiProfile
from cabin.pihost.remote import Remote, remote_path
from cabin.telemetry.redact import scrub_text

DATE_TIMEOUT_S = 10
EXPORT_TIMEOUT_S = 180
COPY_TIMEOUT_S = 120
JOURNAL_TIMEOUT_S = 60
MAX_MEMBER_BYTES = 64 * 1024 * 1024
MAX_TOTAL_BYTES = 256 * 1024 * 1024
LINK_PROFILE_FIELDS = ("ssh_target", "url", "cert_sha256", "source", "ref", "python", "paired_at")

_DURATION_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*([smhd])$", re.IGNORECASE)
_DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_UNIT = {"s": "s", "m": "min", "h": "h", "d": "d"}


@dataclasses.dataclass
class PiBundle:
    files: dict[str, bytes]
    link: dict


def clock_offset(t0: float, pi_ts: float, t1: float) -> tuple[float, float]:
    """Hub minus Pi, taken at the midpoint of the timed call, and the round-trip time."""
    return (t0 + t1) / 2 - pi_ts, t1 - t0


def journal_since(spec: str) -> str:
    """Convert `30m` / `2h` / `7d` into journalctl's relative form (`-30min`, `-2h`, `-7d`)."""
    m = _DURATION_RE.match(spec.strip())
    if not m:
        raise ValueError(f"invalid duration {spec!r}")
    amount = m.group(1)
    if "." in amount:
        amount = str(int(float(amount) * {"s": 1, "m": 60, "h": 3600, "d": 86400}[m.group(2).lower()]))
        return f"-{amount}s"
    return f"-{amount}{_UNIT[m.group(2).lower()]}"


def _unreachable(reason: str) -> PiBundle:
    return PiBundle(files={"pi/UNREACHABLE.txt": (scrub_text(reason) + "\n").encode()}, link={})


def _brief(text: str) -> str:
    lines = [ln for ln in (text or "").strip().splitlines() if ln.strip()]
    return lines[-1][:200] if lines else "no output"


def _safe_member(name: str) -> bool:
    if not name or name.endswith("/") or name.startswith(("/", "\\")) or "\\" in name:
        return False
    return ".." not in name.split("/")


def _journal_cmd(since: str | None, day: str | None, last: int | None) -> str:
    cmd = "journalctl --user-unit nova-peripheral --no-pager -o short-iso"
    if since:
        cmd += f" --since {shlex.quote(journal_since(since))}"
    elif day:
        cmd += f" --since {shlex.quote(day + ' 00:00:00')} --until {shlex.quote(day + ' 23:59:59')}"
    if last:
        cmd += f" -n {int(last)}"
    return cmd


def collect_pi_bundle(profile: PiProfile, remote: Remote, *, since: str | None, day: str | None,
                      last: int | None, workdir: Path, env_file: Path,
                      include_setup: bool = False) -> PiBundle:
    if not (since or day or last):
        since = "24h"
    try:
        journal_cmd = _journal_cmd(since, day, last)
    except ValueError as exc:
        return _unreachable(f"Invalid export window: {exc}")
    t0 = time.time()
    try:
        res = remote.run("date +%s.%N", timeout=DATE_TIMEOUT_S)
    except OSError as exc:
        return _unreachable(f"Pi unreachable: {type(exc).__name__}: {exc}")
    t1 = time.time()
    if not res.ok:
        return _unreachable(f"Pi unreachable (rc {res.rc}): {_brief(res.err)}")
    try:
        pi_ts = float(res.out.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return _unreachable("Pi clock reading was not a number")
    offset, rtt = clock_offset(t0, pi_ts, t1)

    files: dict[str, bytes] = {}
    try:
        files.update(_pull_export(profile, remote, since=since, day=day, last=last,
                                  workdir=workdir, include_setup=include_setup))
    except _ExportFailed as exc:
        files["pi/EXPORT_FAILED.txt"] = (scrub_text(str(exc)) + "\n").encode()
    except (OSError, zipfile.BadZipFile) as exc:
        files["pi/EXPORT_FAILED.txt"] = (scrub_text(f"{type(exc).__name__}: {exc}") + "\n").encode()

    try:
        jres = remote.run(journal_cmd, timeout=JOURNAL_TIMEOUT_S)
        journal = jres.out if jres.ok else f"journal unavailable (rc {jres.rc}): {_brief(jres.err)}\n"
    except OSError as exc:
        journal = f"journal unavailable: {type(exc).__name__}: {exc}\n"
    files["pi/journal.txt"] = scrub_text(journal).encode()
    files["pi/check.json"] = _checks_json(profile, remote, env_file)

    link = {"offset_s": offset, "rtt_s": rtt}
    link.update({k: getattr(profile, k) for k in LINK_PROFILE_FIELDS})
    return PiBundle(files=files, link=link)


class _ExportFailed(Exception):
    pass


def _pull_export(profile: PiProfile, remote: Remote, *, since, day, last, workdir: Path,
                 include_setup: bool = False) -> dict[str, bytes]:
    home = profile.home.rstrip("/") or "~"
    stamp = time.strftime("%Y%m%d-%H%M%S")
    zip_rel = f"{home}/exports/pi-{stamp}.zip"
    flags = ""
    if since:
        flags += f" --since {shlex.quote(since)}"
    if day:
        flags += f" --day {shlex.quote(day)}"
    if last:
        flags += f" --last {int(last)}"
    if include_setup:
        flags += " --setup"
    nova = remote_path(f"{home}/nova-cabin/.venv/bin/nova")
    cmd = (
        f"p={remote_path(zip_rel)}; mkdir -p \"$(dirname \"$p\")\" && "
        f"{{ {nova} --env {remote_path(home + '/config/daemon.env')} "
        f"logs --export \"$p\" --no-pi --no-doctor{flags} >/dev/null && printf '%s\\n' \"$p\"; }} "
        f"|| {{ rc=$?; rm -f \"$p\"; exit $rc; }}"
    )
    res = remote.run(cmd, timeout=EXPORT_TIMEOUT_S)
    if not res.ok:
        raise _ExportFailed(f"Pi export failed (rc {res.rc}): {_brief(res.err)}")
    pi_zip = (res.out.strip().splitlines() or [zip_rel])[-1]

    workdir.mkdir(parents=True, exist_ok=True)
    local = workdir / f"pi-{stamp}.zip"
    try:
        got = remote.copy_from(pi_zip, local, timeout=COPY_TIMEOUT_S)
        if not got.ok:
            raise _ExportFailed(f"Copying the Pi export failed (rc {got.rc}): {_brief(got.err)}")
        return _extract(local)
    finally:
        try:
            remote.run(f"rm -f {remote_path(pi_zip)}", timeout=DATE_TIMEOUT_S)
        finally:
            local.unlink(missing_ok=True)


def _extract(path: Path) -> dict[str, bytes]:
    out: dict[str, bytes] = {}
    skipped: list[str] = []
    total = 0
    with zipfile.ZipFile(path) as zf:
        for info in zf.infolist():
            if not _safe_member(info.filename):
                continue
            if info.file_size > MAX_MEMBER_BYTES:
                skipped.append(f"{info.filename}: {info.file_size} bytes exceeds the {MAX_MEMBER_BYTES} byte member limit")
                continue
            if total + info.file_size > MAX_TOTAL_BYTES:
                skipped.append(f"{info.filename}: total limit of {MAX_TOTAL_BYTES} bytes reached")
                continue
            data = zf.read(info)
            total += len(data)
            out[f"pi/{info.filename}"] = data
    if skipped:
        out["pi/TRUNCATED.txt"] = ("\n".join(skipped) + "\n").encode()
    return out


def _checks_json(profile: PiProfile, remote: Remote, env_file: Path) -> bytes:
    import json

    try:
        from cabin.pihost.check import run_checks

        payload: object = [dataclasses.asdict(c) for c in run_checks(profile, remote, env_file=env_file)]
    except Exception as exc:  # the checks are advisory; the export must not fail on them
        payload = {"error": scrub_text(f"{type(exc).__name__}: {exc}")}
    return (json.dumps(payload, indent=2) + "\n").encode()
