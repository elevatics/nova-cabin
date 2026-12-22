"""The `nova pi setup` engine: options, context, step results, the runner and the first six steps."""
from __future__ import annotations

import hashlib
import os
import ipaddress
import json
import re
import secrets
import shlex
import socket
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TypeVar
from urllib.parse import urlsplit, urlunsplit

from cabin.config import Settings
from cabin.peripherals.certs import (
    cert_fingerprint_sha256, fetch_server_cert_pem, trust_cert_pem,
)
from cabin.pihost import envfile, probe, profile, render
from cabin.pihost.remote import Remote, Result
from cabin.server import auth

T = TypeVar("T")

BASE_APT = ["gpsd", "gpsd-clients", "git", "curl", "openssl", "rsync"]
BUILD_APT = ["cmake", "build-essential"]
GROUPS = ["video", "dialout", "plugdev"]
DEFAULT_PYTHON = "3.12"
UV_INSTALL = ('curl -LsSf https://astral.sh/uv/install.sh '
              '| env UV_INSTALL_DIR="$HOME/.local/bin" UV_NO_MODIFY_PATH=1 sh')
_SHA = re.compile(r"^[0-9a-f]{7,40}$")


@dataclass
class SetupOptions:
    target: str
    repo_root: Path
    env_file: Path
    home: str = "~/.nova"
    source: str = "git"
    ref: str | None = None
    via: str | None = None
    yes: bool = False
    no_root: bool = False
    skip_hub: bool = False
    dry_run: bool = False


@dataclass
class StepResult:
    name: str
    status: str  # "ok" | "done" | "skip" | "warn" | "fail"
    detail: str = ""
    fix: str = ""


@dataclass
class Ctx:
    opts: SetupOptions
    remote: Remote
    out: Callable[[str], None]
    ask: Callable[[str], bool]
    facts: dict = field(default_factory=dict)
    state: dict = field(default_factory=dict)
    notes: dict = field(default_factory=dict)
    tty: bool = field(default_factory=lambda: sys.stdin.isatty())

    @property
    def dry(self) -> bool:
        return self.opts.dry_run

    @property
    def home_abs(self) -> str:
        home = self.opts.home
        base = str(self.facts.get("home") or "").rstrip("/")
        if home == "~":
            return base
        if home.startswith("~/"):
            return f"{base}/{home[2:]}"
        return home

    @property
    def clone(self) -> str:
        return self.home_abs + "/nova-cabin"

    @property
    def venv_python(self) -> str:
        return self.clone + "/.venv/bin/python"

    def act(self, desc: str, fn: Callable[[], T]) -> T | None:
        if self.opts.dry_run:
            self.out(f"  would: {desc}")
            return None
        return fn()

    def refresh_facts(self) -> dict:
        res = self.remote.run_python(Path(probe.__file__).read_text())
        if not res.ok:
            raise ValueError(f"probe failed: {res.err.strip() or res.out.strip() or 'no output'}")
        try:
            facts = json.loads(res.out)
        except json.JSONDecodeError as exc:
            raise ValueError("probe output is not JSON") from exc
        if not isinstance(facts, dict):
            raise ValueError("probe output is not a JSON object")
        self.facts = facts
        return facts

    def save_state(self) -> Result | None:
        merged = {**(self.facts.get("state") or {}), **self.state, "installed_at": time.time()}
        text = json.dumps(merged, indent=2, sort_keys=True) + "\n"
        return self.act("write ~/.nova/state/install.json",
                        lambda: self.remote.write_file(f"{self.home_abs}/state/install.json", text,
                                                       mode=0o644))


def https_url(origin: str) -> str:
    origin = origin.strip()
    if "://" in origin:
        parts = urlsplit(origin)
        host = parts.hostname or ""
        if ":" in host:
            host = f"[{host}]"
        if parts.scheme in ("http", "https"):
            port = f":{parts.port}" if parts.port else ""
            return urlunsplit((parts.scheme, host + port, parts.path, parts.query, parts.fragment))
        return urlunsplit(("https", host, parts.path, "", ""))
    m = re.match(r"^(?:[^@/:]+@)?([^:/]+):(.+)$", origin)
    if m:
        return f"https://{m.group(1)}/{m.group(2)}"
    return origin


def pick_python(facts: dict) -> str:
    rsid = facts.get("rsid") or {}
    return rsid.get("py") or DEFAULT_PYTHON


def missing_root_items(facts: dict, *, need_build: bool) -> dict:
    pkgs = facts.get("pkgs") or {}
    wanted = BASE_APT + (BUILD_APT if need_build else [])
    have_groups = set(facts.get("groups") or [])
    return {
        "apt": [p for p in wanted if not pkgs.get(p, False)],
        "linger": not facts.get("linger"),
        "groups": [g for g in GROUPS if g not in have_groups],
    }


def _git(repo_root: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=repo_root, capture_output=True, text=True)
    return done.stdout.rstrip("\n") if done.returncode == 0 else ""


def _minor(version: str | None) -> str:
    return ".".join((version or "").split(".")[:2])


def _fail(name: str, detail: str, fix: str = "") -> StepResult:
    return StepResult(name, "fail", detail, fix)


SSH_KEY_NAMES = ("id_ed25519", "id_ecdsa", "id_rsa")


NETWORK_ERRORS = ("no route to host", "connection timed out", "operation timed out", "could not resolve hostname",
                  "network is unreachable", "connection refused", "host is down")


def _ssh_identity_exists(target: str) -> bool:
    """True when ssh would offer a key: one loaded in an agent, a configured IdentityFile, or a default key."""
    try:
        if subprocess.run(["ssh-add", "-l"], capture_output=True, timeout=5).returncode == 0:
            return True
        cfg = subprocess.run(["ssh", "-G", target], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        cfg = ""
    files = [Path(os.path.expanduser(line.split(None, 1)[1])) for line in cfg.splitlines()
             if line.lower().startswith("identityfile ") and len(line.split(None, 1)) == 2]
    ssh_dir = Path(os.path.expanduser("~/.ssh"))
    return any(f.is_file() for f in [*files, *(ssh_dir / name for name in SSH_KEY_NAMES)])


# sshd drops a source address for a while after failed logins (OpenSSH PerSourcePenalties, MaxStartups);
# the client sees the connection cut before the banner, so a password prompt never comes either.
REFUSED_ERRORS = ("kex_exchange_identification", "connection reset by peer")


def _ssh_problem(ctx: Ctx) -> tuple[str, str]:
    """Why the last key-auth check failed: ("network" | "refused", ssh error line), or ("", "") for a key problem."""
    res = getattr(ctx.remote, "last_check", None)
    if res is None:
        res = ctx.remote.run("true", timeout=10)
    if res.ok:
        return "", ""
    err = (res.err or "").strip()
    last = err.splitlines()[-1] if err else "ssh timed out"
    if res.rc == 124 or any(marker in err.lower() for marker in NETWORK_ERRORS):
        return "network", last
    if any(marker in err.lower() for marker in REFUSED_ERRORS):
        return "refused", last
    return "", ""


def _ssh_problem_fail(target: str, kind: str, line: str) -> StepResult:
    if kind == "network":
        return _fail("connect", f"{target} is not reachable on the network: {line}",
                     "power the Pi on and put it on the same network as this computer (or Tailscale), "
                     "then run nova pi setup again")
    return _fail("connect", f"{target} closed the connection before login: {line}",
                 "the Pi's ssh server blocks this computer for a short time after failed logins; "
                 "wait a minute, then run nova pi setup again")


def _ssh_login(target: str) -> tuple[str, str]:
    """The user and host ssh will actually use for ``target``, after ~/.ssh/config is applied."""
    try:
        out = subprocess.run(["ssh", "-G", target], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError):
        out = ""
    cfg = dict(line.split(None, 1) for line in out.splitlines() if len(line.split(None, 1)) == 2)
    return cfg.get("user", ""), cfg.get("hostname", target.rpartition("@")[2])


def _local_user() -> str:
    import getpass

    try:
        return getpass.getuser()
    except (KeyError, OSError):
        return ""


def step_connect(ctx: Ctx) -> StepResult:
    target = ctx.opts.target
    if ctx.remote.reachable():
        return StepResult("connect", "ok", target)
    kind, line = _ssh_problem(ctx)
    if kind:
        return _ssh_problem_fail(target, kind, line)
    fix = f"ssh-copy-id {target}"
    if ctx.dry:
        return StepResult("connect", "skip", f"dry run, {target} not reachable with key auth", fix)
    has_key = _ssh_identity_exists(target)
    if not has_key:
        keygen_fix = f"ssh-keygen -t ed25519, then nova pi setup {target}"
        if not ctx.tty:
            return _fail("connect", "this computer has no ssh key", keygen_fix)
        if not ctx.ask("Create an ssh key for this computer?"):
            return _fail("connect", "this computer has no ssh key", keygen_fix)
        key_path = os.path.expanduser("~/.ssh/id_ed25519")
        os.makedirs(os.path.dirname(key_path), mode=0o700, exist_ok=True)
        made = subprocess.run(["ssh-keygen", "-t", "ed25519", "-N", "", "-f", key_path, "-q"])
        if made.returncode != 0:
            return _fail("connect", "ssh-keygen failed", keygen_fix)
    if not ctx.tty:
        return _fail("connect", f"cannot reach {target} with key auth", fix)
    user, host = _ssh_login(target)
    login = f"{user}@{host}" if user else target
    guessed = bool(user) and "@" not in target and user == _local_user()
    user_fix = f"if the Pi account is not '{user}', run: nova pi setup <pi-user>@{host}"
    if guessed:
        ctx.out(f"  note: no Pi user given, so ssh logs in as '{user}' (this computer's user)")
        ctx.out(f"        {user_fix}")
    if not ctx.ask(f"Copy this computer's ssh key to {login} (asks {user or 'the'} password on the Pi once)?"):
        return _fail("connect", f"cannot reach {login} with key auth", fix)
    ctx.act(f"ssh-copy-id {login}",
            lambda: subprocess.run(["ssh-copy-id", "-o", "ClearAllForwardings=yes",
                                    "-o", "StrictHostKeyChecking=ask", target]))
    if ctx.remote.reachable():
        return StepResult("connect", "done", f"key installed for {login}")
    kind, line = _ssh_problem(ctx)
    if kind:
        return _ssh_problem_fail(login, kind, line)
    return _fail("connect", f"still cannot reach {login}", user_fix if guessed else fix)


def step_inspect(ctx: Ctx) -> StepResult:
    try:
        facts = ctx.refresh_facts()
    except ValueError as exc:
        return _fail("inspect", str(exc), "run `nova pi check` or ssh to the Pi and test python3")
    model = (facts.get("os") or {}).get("model") or "unknown model"
    detail = f"{model}, Python {facts.get('python3', '?')}, {facts.get('disk_free_gb', '?')} GB free"
    others = [i.get("path", "?") for i in facts.get("installs") or [] if i.get("path") != ctx.clone]
    if others:
        return StepResult("inspect", "warn",
                          f"{detail}; other installs left untouched: {', '.join(others)}")
    return StepResult("inspect", "ok", detail)


def step_root(ctx: Ctx) -> StepResult:
    facts = ctx.facts
    need_build = bool((facts.get("devices") or {}).get("f455")) and facts.get("rsid") is None
    missing = missing_root_items(facts, need_build=need_build)
    parts = []
    if missing["apt"]:
        parts.append("apt " + " ".join(missing["apt"]))
    if missing["linger"]:
        parts.append("linger")
    if missing["groups"]:
        parts.append("groups " + " ".join(missing["groups"]))
    if not parts:
        return StepResult("root", "ok", "nothing to install")
    listing = "; ".join(parts)
    if ctx.opts.no_root:
        return StepResult("root", "warn", f"--no-root, still missing: {listing}",
                          "nova pi setup (in a terminal, without --no-root)")
    if not ctx.tty:
        return StepResult("root", "warn", f"no terminal for sudo, still missing: {listing}",
                          "nova pi setup (in a terminal)")
    script = render.root_script(user=facts.get("user") or "", apt=missing["apt"],
                                linger=missing["linger"], groups=missing["groups"])
    path = f"/tmp/nova-root-{secrets.token_hex(6)}.sh"
    q = shlex.quote(path)

    def run() -> int:
        wrote = ctx.remote.write_file(path, script, mode=0o600)
        if not wrote.ok:
            ctx.notes["root_write_failed"] = True
            return wrote.rc or 1
        return ctx.remote.interactive(f"sudo bash {q}; rc=$?; rm -f {q}; exit $rc")

    rc = ctx.act(f"sudo bash {path} ({listing})", run)
    if rc is None:
        return StepResult("root", "skip", f"dry run, would install: {listing}")
    if ctx.notes.get("root_write_failed"):
        return _fail("root", "could not write root script on the Pi", "check free space and ssh access")
    if rc != 0:
        return _fail("root", f"root script exited {rc}", "nova pi setup (re-run and enter the Pi password)")
    ctx.refresh_facts()
    if missing["groups"]:
        return StepResult("root", "warn", f"{listing}; new groups apply after a reboot",
                          "reboot the Pi so the camera and GPS groups apply")
    return StepResult("root", "done", listing)


def step_uv(ctx: Ctx) -> StepResult:
    tools = ctx.facts.get("tools") or {}
    if tools.get("uv"):
        return StepResult("uv", "ok", str(tools.get("uv_version") or "installed"))
    res = ctx.act("install uv into ~/.local/bin", lambda: ctx.remote.run(UV_INSTALL, timeout=300))
    if res is None:
        return StepResult("uv", "skip", "dry run, would install uv")
    if not res.ok:
        return _fail("uv", (res.err.strip() or "uv installer failed")[-200:],
                     "check the Pi's internet access, then re-run nova pi setup")
    ctx.refresh_facts()
    version = (ctx.facts.get("tools") or {}).get("uv_version") or "installed"
    return StepResult("uv", "done", str(version))


def _commit_label(ctx: Ctx) -> str:
    root = ctx.opts.repo_root
    commit = _git(root, "rev-parse", "--short", "HEAD")
    return commit + ("+dirty" if _git(root, "status", "--porcelain") else "")


def _code_ref(ctx: Ctx) -> tuple[str | None, str]:
    """Return (ref, warning); ref is None when no usable ref exists."""
    root = ctx.opts.repo_root
    if ctx.opts.ref:
        ref = ctx.opts.ref
        return (ref if _SHA.match(ref) or ref.startswith("origin/") else f"origin/{ref}"), ""
    head = _git(root, "rev-parse", "HEAD")
    if head and _git(root, "branch", "-r", "--contains", "HEAD"):
        return head, ""
    branch = _git(root, "rev-parse", "--abbrev-ref", "HEAD")
    if not branch or branch == "HEAD":
        return None, ""
    return (f"origin/{branch}",
            "local commits are not on origin; use --source local")


def _code_git(ctx: Ctx) -> StepResult:
    root = ctx.opts.repo_root
    origin = _git(root, "remote", "get-url", "origin")
    if not origin:
        return _fail("code", "the hub repo has no origin remote", "nova pi setup --source local")
    ref, warning = _code_ref(ctx)
    if ref is None:
        return _fail("code", "the hub is on a detached HEAD that origin does not have",
                     "nova pi setup --source local")
    url = https_url(origin)
    clone, q = ctx.clone, shlex.quote(ctx.clone)
    exists = ctx.remote.run(f"test -d {q}/.git").ok
    if not exists and ctx.remote.run(f'[ -n "$(ls -A {q} 2>/dev/null)" ]').ok:
        return _fail("code", f"{clone} exists but is not a git clone",
                     f"remove {clone} or use --source local")
    if not exists:
        res = ctx.act(f"git clone {url} {clone}", lambda: ctx.remote.run(
            f"mkdir -p {shlex.quote(ctx.home_abs)} && git clone --quiet {shlex.quote(url)} {q}",
            timeout=600))
        if res is not None and not res.ok:
            return _fail("code", (res.err.strip() or "git clone failed")[-200:],
                         "check the Pi can reach the origin over https, or use --source local")
    res = ctx.act(f"git fetch and checkout {ref} in {clone}", lambda: ctx.remote.run(
        f"git -C {q} fetch --quiet origin && "
        f"git -C {q} checkout --quiet --detach {shlex.quote(ref)}", timeout=300))
    if res is not None and not res.ok:
        return _fail("code", (res.err.strip() or "git checkout failed")[-200:],
                     "push the commit to origin or use --source local")
    detail = f"{ref} from {url}"
    if res is None:
        return StepResult("code", "skip", f"dry run, would use {detail}")
    head = ctx.remote.run(f"git -C {q} rev-parse --short HEAD")
    ctx.state["source"] = "git"
    ctx.state["commit"] = head.out.strip() if head.ok and head.out.strip() else _git(
        root, "rev-parse", "--short", "HEAD")
    return StepResult("code", "warn" if warning else "done", f"{detail}; {warning}" if warning else detail)


def _code_local(ctx: Ctx) -> StepResult:
    root = ctx.opts.repo_root
    # A deployed cockpit may be a source mirror without Git metadata.
    files = []
    for pattern in ("cabin/**/*.py", "scripts/*.py", "requirements/peripheral.in",
                    "pyproject.toml", "uv.lock", "README.md", "LICENSE", "setup.sh",
                    "models.lock", "nova", "main.py", "scripts/*.sh"):
        for path in root.glob(pattern):
            rel = path.relative_to(root)
            if any(part.startswith(".") or part == "__pycache__" for part in rel.parts):
                continue
            if path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(root.resolve()):
                files.append(str(rel))
    if "cabin/cli.py" not in files or "pyproject.toml" not in files:
        return _fail("code", "incomplete Nova source tree", "run from a complete cockpit checkout")
    files.sort()
    q = shlex.quote(ctx.clone)

    def push():
        made = ctx.remote.run(f"mkdir -p {q}")
        return made if not made.ok else ctx.remote.rsync_files(root, files, ctx.clone)

    res = ctx.act(f"rsync {len(files)} files to {ctx.clone}", push)
    if res is not None and not res.ok:
        return _fail("code", (res.err.strip() or "rsync failed")[-200:],
                     "check rsync is installed on the Pi and the hub")
    ctx.state["source"] = "local"
    ctx.state["commit"] = _commit_label(ctx)
    if res is None:
        return StepResult("code", "skip", f"dry run, would copy {len(files)} files")
    return StepResult("code", "done", f"{len(files)} files copied")


def step_code(ctx: Ctx) -> StepResult:
    if ctx.opts.source == "local":
        return _code_local(ctx)
    if ctx.opts.source == "git":
        return _code_git(ctx)
    return _fail("code", f"unknown source {ctx.opts.source!r}", "use --source git or --source local")


def step_venv(ctx: Ctx) -> StepResult:
    py = pick_python(ctx.facts)
    clone = ctx.clone
    venv_dir = shlex.quote(clone + "/.venv")
    existing = next((i for i in ctx.facts.get("installs") or [] if i.get("path") == clone), None)
    have = (existing or {}).get("venv_python")
    if have and _minor(have) == _minor(py):
        ctx.state["python"] = py
        return StepResult("venv", "ok", f"Python {have}")
    steps = []
    if have:
        steps.append(f"rm -rf {venv_dir}")
    clear = ""
    if not have and ctx.remote.run(f"test -d {venv_dir}").ok:
        clear = "--clear "
    steps.append(f"cd {shlex.quote(clone)} && uv venv {clear}--python {shlex.quote(py)} .venv")
    desc = (f"recreate .venv on Python {py} (was {have})" if have else f"create .venv on Python {py}")
    res = ctx.act(desc, lambda: ctx.remote.run(" && ".join(steps), timeout=600))
    if res is None:
        return StepResult("venv", "skip", f"dry run, would {desc}")
    if not res.ok:
        return _fail("venv", (res.err.strip() or "uv venv failed")[-200:],
                     f"check uv can fetch Python {py} (internet access on the Pi)")
    ctx.state["python"] = py
    ctx.notes["venv_new"] = True
    return StepResult("venv", "done", f"Python {py}" + (f" (was {have})" if have else ""))


PORT = 8770
SERVICE = "nova-peripheral"
SECRET_KEY = "SESSION_TOKEN_SECRET"
_EXPORT_ARGS = ["uv", "export", "--frozen", "--no-hashes", "--no-emit-project", "--all-extras",
                "--no-header"]


def _uv_export(repo_root: Path) -> str:
    done = subprocess.run(_EXPORT_ARGS, cwd=repo_root, capture_output=True, text=True)
    if done.returncode != 0:
        raise RuntimeError("uv export failed: " + (done.stderr.strip().splitlines() or ["no output"])[-1])
    return done.stdout


def _export_lines(repo_root: Path) -> list[str]:
    return [ln.rstrip() for ln in _uv_export(repo_root).splitlines()
            if ln.strip() and not ln.lstrip().startswith("#") and not ln[0].isspace()]


def export_constraints(repo_root: Path) -> str:
    keep = [ln for ln in _export_lines(repo_root)
            if "==" in ln.split(";", 1)[0] and "@" not in ln.split(";", 1)[0]]
    return "\n".join(keep) + "\n"


def driveos_requirement(repo_root: Path) -> str:
    for ln in _export_lines(repo_root):
        req = ln.split(";", 1)[0].strip()
        if re.match(r"^driveos\s*@\s*git\+", req):
            return req
    raise RuntimeError("uv export has no driveos @ git+ line")


def deps_hash(peripheral_in: str, constraints: str, driveos: str = "") -> str:
    h = hashlib.sha256()
    h.update(peripheral_in.encode())
    h.update(b"\0")
    h.update(constraints.encode())
    h.update(b"\0")
    h.update(driveos.encode())
    return h.hexdigest()


def _tcp_reach(host: str, port: int) -> bool:
    try:
        with socket.create_connection((host, port), timeout=1.5):
            return True
    except OSError:
        return False


def pick_url_host(facts: dict, ssh_hostname: str, via: str | None,
                  reach: Callable[[str, int], bool]) -> str | None:
    addrs = facts.get("addresses") or {}
    lan = list(addrs.get("lan") or [])
    ts = addrs.get("tailscale_ip")
    if via:
        if via == "tailscale":
            return ts or None
        if via == "lan":
            return lan[0] if lan else None
        return via
    if ssh_hostname in lan:
        return ssh_hostname
    for host in lan:
        if reach(host, 22):
            return host
    if ts and reach(ts, 22):
        return ts
    return None


def _tail(text: str, n: int = 20) -> str:
    return "\n".join(text.strip().splitlines()[-n:])


def step_deps(ctx: Ctx) -> StepResult:
    root = ctx.opts.repo_root
    peripheral_in = (root / "requirements" / "peripheral.in").read_text()
    constraints = export_constraints(root)
    driveos = driveos_requirement(root)
    digest = deps_hash(peripheral_in, constraints, driveos)
    existing = next((i for i in ctx.facts.get("installs") or [] if i.get("path") == ctx.clone), None)
    prior = ctx.state.get("deps_hash") or (ctx.facts.get("state") or {}).get("deps_hash")
    cpath = f"{ctx.home_abs}/state/constraints.txt"
    clone, py = shlex.quote(ctx.clone), ".venv/bin/python"
    smoke = f"cd {clone} && {py} -c {shlex.quote('import cabin.peripherals.daemon, fastapi, uvicorn, cv2')}"
    if ((existing or {}).get("venv_python") and prior == digest and not ctx.notes.get("venv_new")
            and ctx.remote.run(smoke, timeout=120).ok):
        return StepResult("deps", "ok", "dependencies unchanged")
    pip = f"cd {clone} && uv pip install --python {py}"
    installs = [
        f"{pip} -r requirements/peripheral.in -c {shlex.quote(cpath)}",
        f"{pip} --no-deps {shlex.quote(driveos)}",
        f"{pip} --no-deps -e .",
    ]

    def run() -> Result:
        wrote = ctx.remote.write_file(cpath, constraints, mode=0o644)
        if not wrote.ok:
            return wrote
        for cmd in [*installs, smoke]:
            res = ctx.remote.run(cmd, timeout=1800)
            if not res.ok:
                return res
        return Result(0, "", "")

    res = ctx.act("install the peripheral dependencies into .venv", run)
    if res is None:
        return StepResult("deps", "skip", "dry run, would install the peripheral dependencies")
    if not res.ok:
        return _fail("deps", _tail(res.err or res.out) or "dependency install failed",
                     "check the Pi's internet access, then re-run nova pi setup")
    ctx.state["deps_hash"] = digest
    return StepResult("deps", "done", "peripheral dependencies installed")


def _sdk_loads(ctx: Ctx, lib_dir: str) -> bool:
    code = "from driveos.biometrics.f455 import load_sdk; load_sdk()"
    cmd = (f"cd {shlex.quote(ctx.clone)} && DRIVEOS_F455_LIB={shlex.quote(lib_dir)} "
           f".venv/bin/python -c {shlex.quote(code)}")
    return ctx.remote.run(cmd, timeout=60).ok


def _record_f455(ctx: Ctx, lib_dir: str) -> None:
    if not lib_dir.startswith(ctx.clone + "/.venv"):
        ctx.state["f455_lib"] = lib_dir


def step_f455(ctx: Ctx) -> StepResult:
    if not (ctx.facts.get("devices") or {}).get("f455"):
        return StepResult("f455", "skip", "no F455 attached")
    rsid = ctx.facts.get("rsid")
    if rsid and ctx.dry:
        return StepResult("f455", "skip",
                          f"dry run, will test the SDK in {rsid['dir']} after the dependencies install")
    if rsid and _sdk_loads(ctx, rsid["dir"]):
        _record_f455(ctx, rsid["dir"])
        return StepResult("f455", "ok", f"SDK in {rsid['dir']}")
    have_cmake = bool((ctx.facts.get("tools") or {}).get("cmake"))
    if not have_cmake:
        return StepResult("f455", "warn", "the F455 SDK is not built and cmake is missing",
                          "run setup again in a terminal so the build tools can be installed")
    rsid_repo = shlex.quote(ctx.home_abs + "/RealSenseID")
    cmd = (f"cd {shlex.quote(ctx.clone)} && RSID_REPO={rsid_repo} "
           f"NOVA_CABIN_DATA={shlex.quote(ctx.home_abs)} SETUP_STEPS=realsense bash setup.sh --yes")
    res = ctx.act("build the F455 SDK (setup.sh realsense)", lambda: ctx.remote.run(cmd, timeout=3600))
    if res is None:
        return StepResult("f455", "skip", "dry run, would build the F455 SDK")
    if not res.ok:
        for line in _tail(res.out + "\n" + res.err).splitlines():
            ctx.out("  " + line)
        return _fail("f455", "the F455 SDK build failed", "see the build output above, then re-run")
    facts = ctx.refresh_facts()
    rsid = facts.get("rsid")
    if not rsid or not _sdk_loads(ctx, rsid["dir"]):
        return _fail("f455", "the SDK was built but does not load", "check the build output on the Pi")
    _record_f455(ctx, rsid["dir"])
    return StepResult("f455", "done", f"SDK built in {rsid['dir']}")


def _paths(ctx: Ctx) -> tuple[str, str, str]:
    base = ctx.home_abs + "/config"
    return base + "/daemon.env", base + "/certs/peripheral.crt", base + "/certs/peripheral.key"


def _vault_secret(env_file: Path) -> str:
    from cabin import vault
    try:
        return vault.read(vault.vault_path(env_file.parent)).get(SECRET_KEY) or ""
    except vault.VaultError:
        return ""


def step_config(ctx: Ctx) -> StepResult:
    env_path, crt, key = _paths(ctx)
    notes = []
    secret = Settings.load(ctx.opts.env_file).get(SECRET_KEY)
    if auth.secret_problem(secret):
        if _vault_secret(ctx.opts.env_file):
            return _fail("config", f"{SECRET_KEY} in the vault is unusable",
                         f"python -m cabin.vault set {SECRET_KEY} (stdin)")
        fresh = secrets.token_urlsafe(36)
        done = ctx.act(f"generate {SECRET_KEY} in {ctx.opts.env_file.name}",
                       lambda: envfile.upsert(ctx.opts.env_file, {SECRET_KEY: fresh}))
        if done is not None:
            secret = fresh
        notes.append(f"{SECRET_KEY} generated")
    facts = ctx.facts
    addrs = facts.get("addresses") or {}
    wanted = render.cert_sans(lan=list(addrs.get("lan") or []), hostname=facts.get("hostname") or "nova-pi",
                              ts_ip=addrs.get("tailscale_ip"), ts_name=addrs.get("tailscale_name"))
    via = ctx.opts.via
    if via and via not in ("lan", "tailscale"):
        try:
            ipaddress.ip_address(via)
            extra = f"IP:{via}"
        except ValueError:
            extra = f"DNS:{via}"
        if extra not in wanted:
            wanted.append(extra)
    cert = facts.get("cert") or {}
    if not cert.get("exists") or not set(wanted) <= set(cert.get("sans") or []):
        res = ctx.act("generate the TLS certificate", lambda: ctx.remote.run_script(
            render.cert_script(sans=wanted, crt=crt, key=key), timeout=120))
        if res is not None and not res.ok:
            return _fail("config", (res.err.strip() or "certificate generation failed")[-200:],
                         "check openssl on the Pi")
        notes.append("certificate generated")
    text = render.daemon_env(home_abs=ctx.home_abs, secret=secret, cert=crt, key=key, port=PORT)
    wrote = ctx.act("write ~/.nova/config/daemon.env", lambda: ctx.remote.write_file(env_path, text, mode=0o600))
    if wrote is None:
        return StepResult("config", "skip", "dry run, would write daemon.env"
                          + (f" ({', '.join(notes)})" if notes else ""))
    if not wrote.ok:
        return _fail("config", "could not write daemon.env on the Pi", "check free space and ssh access")
    return StepResult("config", "done", ", ".join(["daemon.env written", *notes]))


def _stop_holder(ctx: Ctx, holder: dict) -> StepResult | None:
    pid = int(holder.get("pid"))
    cmdline = holder.get("cmdline") or "unknown command"
    if not ctx.ask(f"Port {PORT} is used by PID {pid} ({cmdline}). Stop it?"):
        return _fail("service", f"port {PORT} is held by PID {pid} ({cmdline})",
                     "stop that process, then run nova pi setup again")
    res = ctx.act(f"stop PID {pid}", lambda: ctx.remote.run(
        f"kill {pid}; for i in 1 2 3 4 5; do kill -0 {pid} 2>/dev/null || exit 0; sleep 1; done; exit 1",
        timeout=30))
    if res is not None and not res.ok:
        return _fail("service", f"PID {pid} did not stop within 5 s", f"stop PID {pid} by hand, then re-run")
    return None


def step_service(ctx: Ctx) -> StepResult:
    holder = ctx.facts.get("port_8770")
    if holder and not holder.get("ours"):
        if ctx.dry:
            return StepResult("service", "skip", f"dry run, would ask to stop PID {holder.get('pid')} "
                              f"({holder.get('cmdline') or 'unknown command'})")
        failed = _stop_holder(ctx, holder)
        if failed:
            return failed
    home = str(ctx.facts.get("home") or "").rstrip("/")
    if not home:
        return _fail("service", "probe did not report the Pi home directory", "nova pi setup again")
    unit_path = f"{home}/.config/systemd/user/{SERVICE}.service"
    unit = render.unit_text(
        f455_lib=ctx.state.get("f455_lib") or (ctx.facts.get("state") or {}).get("f455_lib"))
    health = (f"for i in $(seq 1 20); do curl -fsk --max-time 2 https://127.0.0.1:{PORT}/healthz "
              f">/dev/null && exit 0; sleep 1; done; exit 1")

    def run() -> Result:
        wrote = ctx.remote.write_file(unit_path, unit, mode=0o644)
        if not wrote.ok:
            return wrote
        cmd = (f"systemctl --user daemon-reload && systemctl --user enable {SERVICE} "
               f"&& systemctl --user restart {SERVICE}")
        res = ctx.remote.run(cmd, timeout=60)
        return res if not res.ok else ctx.remote.run(health, timeout=90)

    res = ctx.act(f"install and restart {SERVICE}", run)
    if res is None:
        return StepResult("service", "skip", f"dry run, would install and restart {SERVICE}")
    if not res.ok:
        log = ctx.remote.run(f"journalctl --user-unit {SERVICE} -n 30 --no-pager", timeout=30)
        return _fail("service", _tail(log.out or log.err or res.err, 30) or f"{SERVICE} did not start",
                     f"journalctl --user-unit {SERVICE} on the Pi")
    pid = ctx.remote.run(f"systemctl --user show -p MainPID --value {SERVICE}", timeout=15).out.strip()
    ss = ctx.remote.run(f"ss -Htlnp 'sport = :{PORT}'", timeout=15).out
    listeners = set(re.findall(r"pid=(\d+)", ss))
    if not pid.isdigit() or pid == "0" or pid not in listeners:
        return _fail("service", f"port {PORT} answers but {SERVICE} is not the listener",
                     "nova pi logs; then nova pi setup")
    ctx.save_state()
    return StepResult("service", "done", f"{SERVICE} healthy on port {PORT}")


def _netloc(host: str) -> str:
    try:
        v6 = ipaddress.ip_address(host).version == 6
    except ValueError:
        v6 = False
    return f"[{host}]" if v6 else host


def _new_backup(env_file: Path, before: set[str]) -> str:
    now = {p.name for p in env_file.parent.glob(env_file.name + ".bak-*")}
    return next(iter(sorted(now - before)), "")


def step_hub(ctx: Ctx) -> StepResult:
    if ctx.opts.skip_hub:
        return StepResult("hub", "skip", "--skip-hub")
    if ctx.dry:
        ctx.out("  would: pair this computer with the Pi (trust certificate, write PERIPHERAL_* keys)")
        return StepResult("hub", "skip", "dry run, would pair this computer with the Pi")
    _env, crt, _key = _paths(ctx)
    pem = ctx.remote.read_file(crt)
    if not pem:
        return _fail("hub", "could not read the Pi certificate", "re-run nova pi setup")
    host = pick_url_host(ctx.facts, ctx.remote.ssh_hostname(), ctx.opts.via, _tcp_reach)
    if not host:
        return _fail("hub", "no Pi address is reachable from this computer",
                     "use --via <address|lan|tailscale>")
    netloc = _netloc(host)
    try:
        _served, served_fp = fetch_server_cert_pem(netloc, PORT)
    except (OSError, ValueError, RuntimeError) as exc:
        return _fail("hub", f"cannot reach https://{netloc}:{PORT}: {exc}", "check the service step")
    fingerprint = cert_fingerprint_sha256(pem)
    if served_fp != fingerprint:
        return _fail("hub", "the daemon serves a different certificate than the file on disk",
                     "re-run nova pi setup")
    bundle = trust_cert_pem(pem)
    env_file = ctx.opts.env_file
    before = {p.name for p in env_file.parent.glob(env_file.name + ".bak-*")}
    values = {"PERIPHERAL_MODE": "remote", "PERIPHERAL_URL": f"https://{netloc}:{PORT}",
              "PERIPHERAL_TLS_CA": str(bundle), "PERIPHERAL_AUDIO": "local"}
    changed = envfile.upsert(env_file, values)
    ctx.state["paired_at"] = time.time()
    profile.save(profile.PiProfile(
        ssh_target=ctx.opts.target, home=ctx.opts.home, port=PORT,
        addresses=ctx.facts.get("addresses") or {}, url=values["PERIPHERAL_URL"],
        cert_sha256=fingerprint, source=str(ctx.state.get("source") or ctx.opts.source),
        ref=ctx.opts.ref or "",
        python=str(ctx.state.get("python") or ""), paired_at=ctx.state["paired_at"]))
    backup = _new_backup(env_file, before)
    detail = f"{values['PERIPHERAL_URL']}; updated {', '.join(changed) if changed else 'nothing'}"
    return StepResult("hub", "done", detail + (f"; backup {backup}" if backup else ""))


def step_check(ctx: Ctx) -> StepResult:
    try:
        from cabin.pihost.check import render as render_checks
        from cabin.pihost.check import run_checks
    except ImportError:
        return StepResult("check", "skip", "checks arrive with nova pi check")
    if ctx.dry:
        return StepResult("check", "skip", "dry run, would check the Pi")
    prof = None if ctx.opts.skip_hub else profile.load()
    if prof is None:
        return StepResult("check", "skip", "no paired profile")
    checks = run_checks(prof, ctx.remote, env_file=ctx.opts.env_file, capture_frame=False)
    ctx.out(render_checks(checks))
    fails = sum(1 for c in checks if c.status == "fail")
    warns = sum(1 for c in checks if c.status == "warn")
    status = "fail" if fails else "warn" if warns else "ok"
    return StepResult("check", status, f"{len(checks)} checks: {fails} fail, {warns} warn")


STEPS: list[tuple[str, Callable[[Ctx], StepResult]]] = [
    ("connect", step_connect),
    ("inspect", step_inspect),
    ("root", step_root),
    ("uv", step_uv),
    ("code", step_code),
    ("venv", step_venv),
    ("deps", step_deps),
    ("f455", step_f455),
    ("config", step_config),
    ("service", step_service),
    ("hub", step_hub),
    ("check", step_check),
]


def _default_ask(opts: SetupOptions) -> Callable[[str], bool]:
    if opts.yes:
        return lambda _q: True
    if sys.stdin.isatty():
        return lambda q: input(q + " [y/N] ").strip().lower() in ("y", "yes")
    return lambda _q: False


def format_result(res: StepResult) -> list[str]:
    lines = [f"[{res.name}] {res.status:<4}  {res.detail}"]
    if res.fix:
        lines.append(f"      fix: {res.fix}")
    return lines


def _persist(ctx: Ctx, out: Callable[[str], None]) -> None:
    if not ctx.state or ctx.dry:
        return
    res = ctx.save_state()
    if res is not None and not res.ok:
        out(f"[state] warn  could not write install.json: {res.err.strip() or 'write failed'}")


def run_setup(opts: SetupOptions, *, remote: Remote | None = None, out: Callable[[str], None] = print,
              ask: Callable[[str], bool] | None = None, steps=None) -> int:
    ctx = Ctx(opts=opts, remote=remote or Remote(opts.target), out=out, ask=ask or _default_ask(opts))
    plan = list(steps if steps is not None else STEPS)
    started = time.monotonic()
    completed = 0
    failed = set()
    requires = {
        "inspect": {"connect"}, "root": {"inspect"}, "uv": {"inspect"},
        "code": {"inspect"}, "venv": {"uv", "code"}, "deps": {"venv"},
        "f455": {"deps", "root"}, "config": {"deps", "root"},
        "service": {"config", "f455"}, "hub": {"service"}, "check": {"hub"},
    }
    for index, (name, fn) in enumerate(plan, 1):
        elapsed = time.monotonic() - started
        eta = f"~{int(elapsed * (len(plan) - completed) / completed)}s" if completed and elapsed else "estimating"
        out(f"[{index}/{len(plan)}] {name} | elapsed {int(elapsed)}s | ETA {eta}")
        try:
            blockers = failed.intersection(requires.get(name, ()))
            if blockers:
                failed.add(name)
                res = StepResult(name, "skip", "requires " + ", ".join(sorted(blockers)))
            else:
                res = fn(ctx)
        except Exception as exc:  # a step must never crash the runner
            res = StepResult(name, "fail", f"{type(exc).__name__}: {exc}")
        for line in format_result(res):
            out(line)
        completed += 1
        if res.status == "fail":
            failed.add(name)
            if steps is not None or name in {"connect", "inspect"}:
                break
    _persist(ctx, out)
    return int(bool(failed))
