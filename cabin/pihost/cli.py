"""Argument parsing and dispatch for `nova pi`."""
from __future__ import annotations

import argparse
from pathlib import Path

from cabin.pihost import profile as profiles
from cabin.pihost.remote import Remote

NO_PI = "No Pi paired yet. Run: nova pi setup <ssh-target>"
SERVICE = "nova-peripheral"


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="nova pi", description="Set up, check and manage the Pi peripheral host")
    ap.add_argument("--pi", metavar="TARGET", help="ssh target of the Pi (default: the paired Pi)")
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="COMMAND")
    sp = sub.add_parser("setup", help="install and pair the Pi (first run needs TARGET)")
    sp.add_argument("target", nargs="?", metavar="TARGET")
    sp.add_argument("--yes", action="store_true", help="answer yes to every question")
    sp.add_argument("--no-root", action="store_true", help="skip steps that need sudo, warn instead")
    sp.add_argument("--source", choices=("git", "local"), default=None)
    sp.add_argument("--ref", default=None, help="commit or branch to check out on the Pi")
    sp.add_argument("--home", default=None, help="install directory on the Pi (default ~/.nova)")
    sp.add_argument("--via", default=None, help="address the hub uses: lan, tailscale or an address")
    sp.add_argument("--skip-hub", action="store_true", help="do not touch this computer's .env or trust bundle")
    sp.add_argument("--dry-run", action="store_true", help="print what would change, change nothing")
    sub.add_parser("update", help="re-run setup with the paired Pi's settings")
    cp = sub.add_parser("check", help="full health check; exit 1 on any failure")
    cp.add_argument("--no-frame", action="store_true", help="skip camera capture")
    cp.add_argument("--json", action="store_true", help="print the checks as JSON")
    sub.add_parser("status", help="one-screen summary of the paired Pi")
    sub.add_parser("start", help="start the peripheral service")
    sub.add_parser("stop", help="stop the peripheral service")
    sub.add_parser("restart", help="restart the peripheral service")
    lp = sub.add_parser("logs", help="show the peripheral service log")
    lp.add_argument("-f", "--follow", action="store_true")
    lp.add_argument("-n", "--lines", type=int, default=100)
    return ap


def _repo_root() -> Path:
    import cabin
    return Path(cabin.__file__).resolve().parent.parent


def _setup(args, prof, *, env_file: Path, update: bool) -> int:
    import os
    import time

    from cabin.pihost.setup import SetupOptions, run_setup
    target = args.pi or getattr(args, "target", None) or (prof.ssh_target if prof else None)
    if not target:
        print(NO_PI)
        return 2
    if update and prof is None:
        print(NO_PI)
        return 2
    if update and args.pi and args.pi != prof.ssh_target:
        print(f"update works on the paired Pi ({prof.ssh_target}); "
              f"to pair another Pi run: nova pi setup {args.pi}")
        return 2
    if getattr(args, "home", None) not in (None, "~/.nova"):
        print("only ~/.nova is supported for now")
        return 2
    home = getattr(args, "home", None) or (prof.home if prof else "~/.nova")
    source = getattr(args, "source", None) or (prof.source if prof else "git")
    ref = getattr(args, "ref", None) or (prof.ref if (prof and update and source == "git") else None) or None
    opts = SetupOptions(
        target=target, repo_root=_repo_root(), env_file=env_file, home=home, source=source, ref=ref,
        via=getattr(args, "via", None), yes=getattr(args, "yes", False),
        no_root=getattr(args, "no_root", False) or update,
        skip_hub=getattr(args, "skip_hub", False), dry_run=getattr(args, "dry_run", False))
    from cabin.cli import _paths

    log_dir = _paths(env_file)["logs"]
    log_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(log_dir, 0o700)
    setup_log = log_dir / f"pi-setup-{time.strftime('%Y%m%d-%H%M%S')}.log"

    from cabin.telemetry.redact import scrub_text
    setup_log = setup_log.with_name(f"{setup_log.stem}-{os.getpid()}-{time.time_ns()}.log")
    setup_log.touch(mode=0o600, exist_ok=False)

    def out(line: str) -> None:
        line = scrub_text(line)
        print(line)
        with setup_log.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
        os.chmod(setup_log, 0o600)

    try:
        rc = run_setup(opts, out=out)
        out(f"setup_exit={rc}")
        return rc
    finally:
        os.chmod(setup_log, 0o600)


def _uptime(stamp: str, now: float | None = None) -> str:
    import time
    from datetime import datetime
    text = (stamp or "").strip()
    if not text or text == "n/a":
        return text or "unknown"
    parts = text.split()
    for cand in (" ".join(parts[1:3]), " ".join(parts[:2])):
        try:
            began = datetime.strptime(cand, "%Y-%m-%d %H:%M:%S").timestamp()
        except ValueError:
            continue
        secs = max(int((now if now is not None else time.time()) - began), 0)
        days, rest = divmod(secs, 86400)
        hours, rest = divmod(rest, 3600)
        mins = rest // 60
        return (f"{days}d" if days else "") + f"{hours}h{mins:02d}m"
    return text


def _status(prof, remote: Remote, *, env_file: Path) -> int:
    import json
    import time
    from cabin.pihost import check as checks
    res = remote.run("systemctl --user show nova-peripheral -p ActiveState -p SubState "
                     "-p ActiveEnterTimestamp -p NRestarts", timeout=15)
    kv = {}
    for line in res.out.splitlines():
        k, sep, v = line.partition("=")
        if sep:
            kv[k.strip()] = v.strip()
    active = kv.get("ActiveState") == "active"
    state = (f"{kv.get('ActiveState')} ({kv.get('SubState', '?')})" if kv.get("ActiveState")
             else (res.err.strip() or "unreachable"))
    commit = "unknown"
    raw = remote.read_file(f"{prof.home.rstrip('/')}/state/install.json")
    try:
        data = json.loads(raw) if raw else None
        if isinstance(data, dict) and data.get("commit"):
            commit = str(data["commit"])
    except ValueError:
        pass
    paired = time.strftime("%Y-%m-%d %H:%M", time.localtime(prof.paired_at)) if prof.paired_at else "-"
    print(f"target    {prof.ssh_target}")
    print(f"url       {prof.url or '-'}")
    print(f"python    {prof.python or '-'}")
    print(f"commit    {commit}")
    print(f"paired    {paired}")
    print(f"service   {state}")
    print(f"uptime    {_uptime(kv.get('ActiveEnterTimestamp', '')) if active else '-'}")
    print(f"restarts  {kv.get('NRestarts', 'unknown')}")
    from cabin.config import Settings
    settings = Settings.load(env_file if env_file.is_file() else None)
    try:
        import ssl
        import httpx
        from cabin.peripherals.certs import default_ca_bundle_path
        bundle = Path(settings.get("PERIPHERAL_TLS_CA") or default_ca_bundle_path()).expanduser()
        ctx = ssl.create_default_context(cafile=str(bundle))
        base = (prof.url or f"https://{checks._profile_host(prof)}:{prof.port}").rstrip("/")
        with httpx.Client(verify=ctx, timeout=5.0) as client:
            ok = client.get(base + "/healthz").status_code == 200
        print(f"healthz   {'ok' if ok else 'not ok'}")
    except Exception as exc:
        print(f"healthz   unreachable ({type(exc).__name__})")
        return 1
    return 0 if active and ok else 1


def main(argv: list[str], *, env_file: Path) -> int:
    try:
        return _main(argv, env_file=env_file)
    except KeyboardInterrupt:
        print("\ninterrupted")
        return 130


def _main(argv: list[str], *, env_file: Path) -> int:
    args = _parser().parse_args(argv)
    prof = profiles.load()
    if args.cmd == "setup":
        return _setup(args, prof, env_file=env_file, update=False)
    if args.cmd == "update":
        return _setup(args, prof, env_file=env_file, update=True)
    target = args.pi or (prof.ssh_target if prof else None)
    if not target:
        print(NO_PI)
        return 2
    remote = Remote(target)
    if args.cmd == "logs":
        cmd = f"journalctl --user-unit {SERVICE} -n {int(args.lines)} --no-pager" + (" -f" if args.follow else "")
        return remote.interactive(cmd)
    if args.cmd in ("start", "stop", "restart"):
        res = remote.run(f"systemctl --user {args.cmd} {SERVICE}")
        if res.ok:
            print(f"{args.cmd}: ok")
            return 0
        print(f"{args.cmd}: failed: {res.err.strip() or res.out.strip() or 'no output'}")
        return 1
    if prof is None or prof.ssh_target != target:
        prof = profiles.PiProfile(ssh_target=target)
    if args.cmd == "status":
        return _status(prof, remote, env_file=env_file)
    from cabin.pihost import check as checks
    results = checks.run_checks(prof, remote, env_file=env_file, capture_frame=not args.no_frame)
    print(checks.to_json(results) if args.json else checks.render(results))
    return checks.exit_code(results)
