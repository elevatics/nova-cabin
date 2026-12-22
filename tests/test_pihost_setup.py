import json
import subprocess
import sys
import types
from pathlib import Path

from cabin.pihost import setup
from cabin.pihost.remote import Remote, Result
from cabin.pihost.setup import (
    STEPS, Ctx, SetupOptions, StepResult, https_url, missing_root_items, pick_python, run_setup,
)

CLONE = "/home/pi/.nova/nova-cabin"


def base_facts(**over):
    facts = {
        "home": "/home/pi", "user": "pi", "os": {"model": "Raspberry Pi 5"}, "python3": "3.13.5",
        "tools": {"uv": True, "uv_version": "0.9.1"},
        "pkgs": {p: True for p in setup.BASE_APT + setup.BUILD_APT},
        "disk_free_gb": 40.2, "linger": True, "groups": list(setup.GROUPS),
        "devices": {"f455": False}, "installs": [], "rsid": None,
    }
    facts.update(over)
    return facts


class FakeRemote(Remote):
    def __init__(self, facts=None, answers=None, probe_out=None, reachable=True):
        super().__init__("pi.example")
        self.facts = facts if facts is not None else base_facts()
        self.answers = answers or {}
        self.probe_out = probe_out
        self._reachable = reachable
        self.calls = []

    def _answer(self, text):
        for needle, res in self.answers.items():
            if needle in text:
                return res
        if "show -p MainPID" in text:
            return Result(0, "4321\n", "")
        if "sport = :8770" in text:
            return Result(0, 'LISTEN 0 128 0.0.0.0:8770 0.0.0.0:* users:(("nova",pid=4321,fd=7))\n', "")
        return Result(0, "", "")

    def run(self, cmd, *, input=None, timeout=60):
        self.calls.append(("run", cmd))
        return self._answer(cmd)

    def run_script(self, script, *args, timeout=120):
        self.calls.append(("run_script", script))
        return self._answer(script)

    def run_python(self, code, *args, python="python3", timeout=60):
        self.calls.append(("run_python", code))
        out = self.probe_out if self.probe_out is not None else json.dumps(self.facts)
        return Result(0, out, "")

    def write_file(self, path, text, mode=0o600):
        self.calls.append(("write_file", path, text, mode))
        return Result(0, "", "")

    def rsync_files(self, local_root, rel_paths, remote_dir, timeout=600):
        self.calls.append(("rsync_files", list(rel_paths), remote_dir))
        return Result(0, "", "")

    def interactive(self, cmd):
        self.calls.append(("interactive", cmd))
        return 0

    def reachable(self):
        self.calls.append(("reachable",))
        return self._reachable

    def kinds(self, kind):
        return [c for c in self.calls if c[0] == kind]

    def run_cmds(self):
        return [c[1] for c in self.calls if c[0] == "run"]


def make_ctx(tmp_path, remote=None, *, tty=True, ask=None, facts=None, **opt_kw):
    opts = SetupOptions(**{"target": "pi.example", **opt_kw}, repo_root=tmp_path, env_file=tmp_path / ".env")
    remote = remote or FakeRemote()
    lines = []
    ctx = Ctx(opts=opts, remote=remote, out=lines.append, ask=ask or (lambda _q: False), tty=tty)
    ctx.facts = facts if facts is not None else remote.facts
    ctx.lines = lines
    return ctx


def fake_git(table):
    def _git(repo_root, *args):
        for key, val in table.items():
            if args[:len(key)] == key:
                return val
        return ""
    return _git


GIT_ON_ORIGIN = {
    ("remote", "get-url"): "git@github.com:org/repo.git",
    ("rev-parse", "--short"): "abc1234",
    ("rev-parse", "--abbrev-ref"): "main",
    ("rev-parse", "HEAD"): "a" * 40,
    ("branch", "-r"): "origin/main",
    ("status",): "",
}


def test_dry_run_makes_no_changes(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "_git", fake_git({**GIT_ON_ORIGIN, ("ls-files",): "cabin/cli.py\0"}))
    remote = FakeRemote(facts=base_facts(linger=False, tools={"uv": False}),
                        answers={"test -d": Result(1, "", ""), "ls -A": Result(1, "", "")})
    lines = []
    opts = SetupOptions(target="pi.example", repo_root=tmp_path, env_file=tmp_path / ".env", dry_run=True)
    monkeypatch.setattr(setup.sys.stdin, "isatty", lambda: True, raising=False)
    rc = run_setup(opts, remote=remote, out=lines.append, steps=STEPS[:6])
    assert rc == 0
    for kind in ("write_file", "rsync_files", "interactive"):
        assert remote.kinds(kind) == []
    assert any("would:" in ln for ln in lines)


def test_https_url():
    assert https_url("git@github.com:org/repo.git") == "https://github.com/org/repo.git"
    assert https_url("https://github.com/org/repo.git") == "https://github.com/org/repo.git"
    assert https_url("ssh://git@example.org/org/repo.git") == "https://example.org/org/repo.git"


def test_pick_python_and_missing_items():
    assert pick_python({"rsid": {"py": "3.13"}}) == "3.13"
    assert pick_python({"rsid": None}) == "3.12"
    facts = base_facts(pkgs={"git": True}, linger=False, groups=["video"])
    miss = missing_root_items(facts, need_build=True)
    assert "cmake" in miss["apt"] and "git" not in miss["apt"]
    assert miss["linger"] is True and miss["groups"] == ["dialout", "plugdev"]
    assert "cmake" not in missing_root_items(facts, need_build=False)["apt"]


def test_root_nothing_missing_is_ok(tmp_path):
    res = setup.step_root(make_ctx(tmp_path))
    assert res.status == "ok"


def test_root_no_root_warns_with_items(tmp_path):
    ctx = make_ctx(tmp_path, facts=base_facts(linger=False), no_root=True)
    res = setup.step_root(ctx)
    assert res.status == "warn" and "linger" in res.detail
    assert ctx.remote.kinds("interactive") == []


def test_root_without_tty_never_prompts(tmp_path):
    asked = []
    ctx = make_ctx(tmp_path, facts=base_facts(linger=False), tty=False,
                   ask=lambda q: asked.append(q) or True)
    res = setup.step_root(ctx)
    assert res.status == "warn" and "linger" in res.detail and res.fix
    assert asked == []
    assert ctx.remote.kinds("interactive") == []


def test_root_runs_one_sudo_script(tmp_path):
    ctx = make_ctx(tmp_path, facts=base_facts(linger=False))
    res = setup.step_root(ctx)
    assert res.status == "done"
    calls = ctx.remote.kinds("interactive")
    assert len(calls) == 1 and "sudo bash /tmp/nova-root-" in calls[0][1]
    script = ctx.remote.kinds("write_file")[0]
    assert script[1].startswith("/tmp/nova-root-") and "enable-linger" in script[2]


def test_code_local_rsyncs_tracked_files(tmp_path, monkeypatch):
    listing = "cabin/cli.py\0pyproject.toml\0.env\0gone.py\0"
    monkeypatch.setattr(setup, "_git", fake_git({**GIT_ON_ORIGIN, ("ls-files",): listing,
                                                 ("status",): " M x"}))
    for name in ("cabin/cli.py", "pyproject.toml"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("x")
    ctx = make_ctx(tmp_path, source="local")
    res = setup.step_code(ctx)
    assert res.status == "done"
    files = ctx.remote.kinds("rsync_files")[0][1]
    assert "cabin/cli.py" in files and ".env" not in files and "gone.py" not in files
    assert ctx.state == {"source": "local", "commit": "abc1234+dirty"}


def test_code_git_uses_https_origin(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "_git", fake_git(GIT_ON_ORIGIN))
    remote = FakeRemote(answers={"test -d": Result(1, "", ""), "ls -A": Result(1, "", "")})
    ctx = make_ctx(tmp_path, remote)
    res = setup.step_code(ctx)
    assert res.status == "done"
    cmds = remote.run_cmds()
    assert any("git clone" in c and "https://github.com/org/repo.git" in c for c in cmds)
    assert any("checkout --quiet --detach " + "a" * 40 in c for c in cmds)
    assert ctx.state["commit"] == "abc1234"


def test_code_git_warns_when_head_not_on_origin(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "_git", fake_git({**GIT_ON_ORIGIN, ("branch", "-r"): ""}))
    ctx = make_ctx(tmp_path)
    res = setup.step_code(ctx)
    assert res.status == "warn" and "--source local" in res.detail
    assert any("--detach origin/main" in c for c in ctx.remote.run_cmds())


def test_code_git_branch_ref_checks_out_origin_branch(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "_git", fake_git(GIT_ON_ORIGIN))
    ctx = make_ctx(tmp_path, ref="feature/x")
    setup.step_code(ctx)
    assert any("--detach origin/feature/x" in c for c in ctx.remote.run_cmds())


def test_venv_recreated_on_python_mismatch(tmp_path):
    facts = base_facts(rsid={"dir": "/x", "py": "3.13"},
                       installs=[{"path": CLONE, "commit": "abc", "venv_python": "3.12.8"}])
    ctx = make_ctx(tmp_path, facts=facts)
    res = setup.step_venv(ctx)
    assert res.status == "done"
    cmd = ctx.remote.run_cmds()[-1]
    assert f"rm -rf {CLONE}/.venv" in cmd
    assert cmd.index("rm -rf") < cmd.index("uv venv --python 3.13")
    assert ctx.state["python"] == "3.13"


def test_venv_kept_when_minor_matches(tmp_path):
    facts = base_facts(rsid={"dir": "/x", "py": "3.13"},
                       installs=[{"path": CLONE, "commit": "abc", "venv_python": "3.13.5"}])
    ctx = make_ctx(tmp_path, facts=facts)
    assert setup.step_venv(ctx).status == "ok"
    assert ctx.remote.run_cmds() == []


def test_venv_created_when_missing(tmp_path):
    ctx = make_ctx(tmp_path, FakeRemote(answers={"test -d": Result(1, "", "")}))
    assert setup.step_venv(ctx).status == "done"
    cmd = ctx.remote.run_cmds()[-1]
    assert "rm -rf" not in cmd and "uv venv --python 3.12 .venv" in cmd and "--clear" not in cmd


def test_inspect_not_json_fails(tmp_path):
    ctx = make_ctx(tmp_path, FakeRemote(probe_out="not json"))
    assert setup.step_inspect(ctx).status == "fail"


def test_inspect_warns_about_other_installs(tmp_path):
    facts = base_facts(installs=[{"path": "/home/pi/dev/nova-cabin", "commit": "x", "venv_python": None}])
    ctx = make_ctx(tmp_path, FakeRemote(facts=facts))
    res = setup.step_inspect(ctx)
    assert res.status == "warn" and "/home/pi/dev/nova-cabin" in res.detail
    assert "Raspberry Pi 5" in res.detail and "40.2 GB" in res.detail


def test_connect_without_tty_fails_with_fix(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "_ssh_identity_exists", lambda *_: True)
    ctx = make_ctx(tmp_path, FakeRemote(reachable=False), tty=False)
    res = setup.step_connect(ctx)
    assert res.status == "fail" and res.fix == "ssh-copy-id pi.example"


def test_home_abs_paths(tmp_path):
    ctx = make_ctx(tmp_path)
    assert ctx.home_abs == "/home/pi/.nova" and ctx.clone == CLONE
    assert ctx.venv_python == CLONE + "/.venv/bin/python"
    assert make_ctx(tmp_path, home="/srv/nova").home_abs == "/srv/nova"


def test_run_setup_output_format_and_stops_after_first_fail(tmp_path):
    called = []

    def ok(ctx):
        called.append("a")
        return StepResult("a", "ok", "fine")

    def bad(ctx):
        called.append("b")
        return StepResult("b", "fail", "broken", fix="do this")

    def never(ctx):
        called.append("c")
        return StepResult("c", "ok")

    lines = []
    opts = SetupOptions(target="pi.example", repo_root=tmp_path, env_file=tmp_path / ".env")
    rc = run_setup(opts, remote=FakeRemote(), out=lines.append,
                   steps=[("a", ok), ("b", bad), ("c", never)])
    assert rc == 1 and called == ["a", "b"]
    assert lines[0].startswith("[1/3] a | elapsed ")
    assert lines[1] == "[a] ok    fine"
    assert lines[2].startswith("[2/3] b | elapsed ")
    assert lines[3:] == ["[b] fail  broken", "      fix: do this"]


def test_run_setup_returns_zero_on_warn(tmp_path):
    opts = SetupOptions(target="pi.example", repo_root=tmp_path, env_file=tmp_path / ".env")
    rc = run_setup(opts, remote=FakeRemote(), out=lambda _l: None,
                   steps=[("a", lambda c: StepResult("a", "warn", "careful"))])
    assert rc == 0


def test_https_url_strips_credentials():
    assert https_url("https://user:tok@github.com/org/repo.git") == "https://github.com/org/repo.git"
    assert https_url("ssh://user:tok@example.org:2222/org/repo.git") == "https://example.org/org/repo.git"
    assert https_url("https://tok@example.org:8443/a.git") == "https://example.org:8443/a.git"


def test_credentialed_origin_never_leaks(tmp_path, monkeypatch):
    table = {**GIT_ON_ORIGIN, ("remote", "get-url"): "https://user:tok@github.com/org/repo.git"}
    monkeypatch.setattr(setup, "_git", fake_git(table))
    remote = FakeRemote(answers={"test -d": Result(1, "", ""), "ls -A": Result(1, "", "")})
    ctx = make_ctx(tmp_path, remote)
    res = setup.step_code(ctx)
    blob = repr(remote.calls) + "\n".join(ctx.lines) + res.detail + res.fix
    assert "tok" not in blob


def test_state_saved_when_later_step_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "_git", fake_git(GIT_ON_ORIGIN))
    remote = FakeRemote(answers={"rev-parse --short": Result(0, "def5678\n", "")})
    opts = SetupOptions(target="pi.example", repo_root=tmp_path, env_file=tmp_path / ".env")
    steps = [("inspect", setup.step_inspect), ("code", setup.step_code),
             ("boom", lambda c: StepResult("boom", "fail", "bad"))]
    assert run_setup(opts, remote=remote, out=lambda _l: None, steps=steps) == 1
    writes = [c for c in remote.kinds("write_file") if c[1].endswith("state/install.json")]
    assert writes and '"commit": "def5678"' in writes[0][2]


def test_state_write_failure_warns(tmp_path):
    remote = FakeRemote()
    remote.write_file = lambda path, text, mode=0o600: Result(1, "", "disk full")
    lines = []
    opts = SetupOptions(target="pi.example", repo_root=tmp_path, env_file=tmp_path / ".env")

    def step(ctx):
        ctx.state["x"] = 1
        return StepResult("a", "ok")

    assert run_setup(opts, remote=remote, out=lines.append, steps=[("a", step)]) == 0
    assert any(ln.startswith("[state] warn") and "disk full" in ln for ln in lines)


def test_code_git_fails_when_clone_not_a_repo(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "_git", fake_git(GIT_ON_ORIGIN))
    ctx = make_ctx(tmp_path, FakeRemote(answers={"test -d": Result(1, "", "")}))
    res = setup.step_code(ctx)
    assert res.status == "fail" and res.fix == f"remove {CLONE} or use --source local"


def test_venv_clear_when_dir_exists_but_version_unknown(tmp_path):
    ctx = make_ctx(tmp_path)
    setup.step_venv(ctx)
    assert "uv venv --clear --python 3.12 .venv" in ctx.remote.run_cmds()[-1]


def test_connect_dry_run_skips_when_unreachable(tmp_path):
    ctx = make_ctx(tmp_path, FakeRemote(reachable=False), dry_run=True)
    assert setup.step_connect(ctx).status == "skip"


def test_root_write_failure_message(tmp_path):
    remote = FakeRemote(facts=base_facts(linger=False))
    remote.write_file = lambda path, text, mode=0o600: Result(1, "", "no space")
    res = setup.step_root(make_ctx(tmp_path, remote))
    assert res.status == "fail" and "could not write root script" in res.detail


# ---- steps 7-12 ----

EXPORT = """\
# This file was autogenerated by uv
fastapi==0.165.0 ; python_version >= "3.12"
    # via nova-cabin
uvicorn==0.40.0
driveos @ git+https://example.org/org/driveos.git@abc123 ; sys_platform == "linux"
other @ file:///tmp/x
"""

SECRET = "s" * 48


def with_export(monkeypatch, text=EXPORT):
    monkeypatch.setattr(setup, "_uv_export", lambda root: text)


def all_text(ctx):
    r = ctx.remote
    parts = [str(c) for c in r.calls] + list(ctx.lines)
    return "\n".join(parts)


def test_export_constraints_keeps_pins_only(tmp_path, monkeypatch):
    with_export(monkeypatch)
    cons = setup.export_constraints(tmp_path)
    assert "fastapi==0.165.0" in cons and "uvicorn==0.40.0" in cons
    assert "@" not in cons and "autogenerated" not in cons
    req = setup.driveos_requirement(tmp_path)
    assert req == "driveos @ git+https://example.org/org/driveos.git@abc123" and ";" not in req


def deps_ctx(tmp_path, monkeypatch, **facts):
    with_export(monkeypatch)
    (tmp_path / "requirements").mkdir(exist_ok=True)
    (tmp_path / "requirements" / "peripheral.in").write_text("fastapi\n")
    f = base_facts(installs=[{"path": CLONE, "commit": "abc", "venv_python": "3.12.8"}], **facts)
    return make_ctx(tmp_path, facts=f, remote=FakeRemote(facts=f))


def test_deps_skipped_when_hash_matches(tmp_path, monkeypatch):
    ctx = deps_ctx(tmp_path, monkeypatch)
    digest = setup.deps_hash("fastapi\n", setup.export_constraints(tmp_path),
                             setup.driveos_requirement(tmp_path))
    ctx.state["deps_hash"] = digest
    assert setup.step_deps(ctx).status == "ok"
    cmds = ctx.remote.run_cmds()
    assert len(cmds) == 1 and "import cabin.peripherals.daemon" in cmds[0]


def test_deps_runs_three_installs_then_smoke(tmp_path, monkeypatch):
    ctx = deps_ctx(tmp_path, monkeypatch)
    res = setup.step_deps(ctx)
    assert res.status == "done" and ctx.state["deps_hash"]
    cmds = ctx.remote.run_cmds()
    assert "-r requirements/peripheral.in -c" in cmds[0]
    assert "--no-deps 'driveos @ git+https://example.org/org/driveos.git@abc123'" in cmds[1]
    assert "--no-deps -e ." in cmds[2]
    assert "import cabin.peripherals.daemon" in cmds[3]
    assert ctx.remote.kinds("write_file")[0][1].endswith("/state/constraints.txt")


def test_deps_failure_shows_stderr_tail(tmp_path, monkeypatch):
    ctx = deps_ctx(tmp_path, monkeypatch)
    ctx.remote.answers = {"-r requirements": Result(1, "", "\n".join(f"line{i}" for i in range(30)))}
    res = setup.step_deps(ctx)
    assert res.status == "fail" and "line29" in res.detail and "line5" not in res.detail
    assert "deps_hash" not in ctx.state


def config_ctx(tmp_path, monkeypatch, *, env_text="", cert=None, **facts):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    for k in ("SESSION_TOKEN_SECRET",):
        monkeypatch.delenv(k, raising=False)
    env = tmp_path / ".env"
    env.write_text(env_text)
    f = base_facts(hostname="pi", addresses={"lan": ["192.0.2.10"], "tailscale_ip": "100.64.0.10",
                                             "tailscale_name": None},
                   cert=cert or {"exists": False, "sans": []}, **facts)
    return make_ctx(tmp_path, facts=f, remote=FakeRemote(facts=f))


def test_config_secret_only_on_stdin(tmp_path, monkeypatch):
    ctx = config_ctx(tmp_path, monkeypatch, env_text=f"SESSION_TOKEN_SECRET={SECRET}\n")
    res = setup.step_config(ctx)
    assert res.status == "done"
    writes = [c for c in ctx.remote.kinds("write_file") if c[1].endswith("daemon.env")]
    assert writes and SECRET in writes[0][2] and writes[0][3] == 0o600
    for call in ctx.remote.calls:
        if call[0] != "write_file":
            assert SECRET not in str(call)
    assert SECRET not in res.detail and SECRET not in "\n".join(ctx.lines)


def test_config_generates_secret_when_hub_has_none(tmp_path, monkeypatch):
    ctx = config_ctx(tmp_path, monkeypatch)
    res = setup.step_config(ctx)
    assert res.status == "done"
    line = next(ln for ln in (tmp_path / ".env").read_text().splitlines()
                if ln.startswith("SESSION_TOKEN_SECRET="))
    secret = line.split("=", 1)[1]
    assert len(secret) == 48
    daemon = [c for c in ctx.remote.kinds("write_file") if c[1].endswith("daemon.env")][0]
    assert f"SESSION_TOKEN_SECRET={secret}" in daemon[2]
    others = [c for c in ctx.remote.calls if c[0] != "write_file"]
    assert secret not in str(others) and secret not in "\n".join(ctx.lines) and secret not in res.detail


def test_config_regenerates_cert_when_san_missing(tmp_path, monkeypatch):
    ctx = config_ctx(tmp_path, monkeypatch, env_text=f"SESSION_TOKEN_SECRET={SECRET}\n",
                     cert={"exists": True, "sans": ["IP:192.0.2.10"]})
    setup.step_config(ctx)
    scripts = ctx.remote.kinds("run_script")
    assert scripts and "IP:100.64.0.10" in scripts[0][1] and "DNS:pi.local" in scripts[0][1]


def test_config_keeps_cert_when_sans_cover(tmp_path, monkeypatch):
    ctx = config_ctx(tmp_path, monkeypatch, env_text=f"SESSION_TOKEN_SECRET={SECRET}\n",
                     cert={"exists": True, "sans": ["IP:192.0.2.10", "IP:100.64.0.10", "DNS:pi.local"]})
    setup.step_config(ctx)
    assert ctx.remote.kinds("run_script") == []


def test_service_asks_before_stopping_foreign_port_holder(tmp_path):
    holder = {"pid": 4242, "cmdline": "python old_daemon.py", "ours": False}
    asked = []
    ctx = make_ctx(tmp_path, facts=base_facts(port_8770=holder),
                   ask=lambda q: asked.append(q) or False)
    res = setup.step_service(ctx)
    assert res.status == "fail" and "stop that process" in res.fix
    assert "PID 4242" in asked[0] and "python old_daemon.py" in asked[0]
    assert not any("kill 4242" in c for c in ctx.remote.run_cmds())
    ctx = make_ctx(tmp_path, facts=base_facts(port_8770=holder, home="/home/pi"), ask=lambda q: True)
    res = setup.step_service(ctx)
    cmds = ctx.remote.run_cmds()
    assert res.status == "done" and any("kill 4242" in c for c in cmds)
    assert any("restart nova-peripheral" in c for c in cmds)
    assert any("/healthz" in c for c in cmds)


def test_service_failure_shows_journal(tmp_path):
    remote = FakeRemote(answers={"/healthz": Result(1, "", ""),
                                 "journalctl": Result(0, "boom at startup", "")})
    ctx = make_ctx(tmp_path, remote=remote)
    res = setup.step_service(ctx)
    assert res.status == "fail" and "boom at startup" in res.detail


def test_pick_url_host():
    facts = {"addresses": {"lan": ["192.0.2.10"], "tailscale_ip": "100.64.0.10"}}
    never = lambda h, p: False
    assert setup.pick_url_host(facts, "192.0.2.10", None, never) == "192.0.2.10"
    assert setup.pick_url_host(facts, "pi.example", "tailscale", never) == "100.64.0.10"
    assert setup.pick_url_host(facts, "pi.example", None, lambda h, p: h == "192.0.2.10") == "192.0.2.10"
    assert setup.pick_url_host(facts, "pi.example", None, lambda h, p: h == "100.64.0.10") == "100.64.0.10"
    assert setup.pick_url_host(facts, "pi.example", None, never) is None


PEM = "-----BEGIN CERTIFICATE-----\nAAAA\n-----END CERTIFICATE-----\n"


def hub_ctx(tmp_path, monkeypatch, served_fp):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    f = base_facts(addresses={"lan": ["192.0.2.10"], "tailscale_ip": None})
    remote = FakeRemote(facts=f, answers={"cat ": Result(0, PEM, "")})
    remote.read_file = lambda path: PEM
    remote.ssh_hostname = lambda: "192.0.2.10"
    monkeypatch.setattr(setup, "fetch_server_cert_pem", lambda host, port: (PEM, served_fp))
    monkeypatch.setattr(setup, "cert_fingerprint_sha256", lambda pem: "AA:BB")
    bundle = tmp_path / "xdg" / "ca.crt"
    monkeypatch.setattr(setup, "trust_cert_pem", lambda pem: bundle)
    ctx = make_ctx(tmp_path, facts=f, remote=remote)
    ctx.state.update(source="git", commit="abc1234", python="3.12")
    return ctx, bundle


def test_hub_refuses_on_fingerprint_mismatch(tmp_path, monkeypatch):
    ctx, _ = hub_ctx(tmp_path, monkeypatch, "CC:DD")
    trusted, saved = [], []
    monkeypatch.setattr(setup, "trust_cert_pem", lambda pem: trusted.append(pem))
    monkeypatch.setattr(setup.profile, "save", lambda p, *a: saved.append(p))
    res = setup.step_hub(ctx)
    assert res.status == "fail" and "different certificate" in res.detail
    assert not (tmp_path / ".env").exists()
    assert trusted == [] and saved == []


def test_hub_updates_env_and_profile(tmp_path, monkeypatch):
    ctx, bundle = hub_ctx(tmp_path, monkeypatch, "AA:BB")
    (tmp_path / ".env").write_text("PERIPHERAL_MODE=local\n")
    res = setup.step_hub(ctx)
    assert res.status == "done" and ".env.bak-" in res.detail
    env = (tmp_path / ".env").read_text()
    assert "PERIPHERAL_MODE=remote" in env
    assert "PERIPHERAL_URL=https://192.0.2.10:8770" in env
    assert f"PERIPHERAL_TLS_CA={bundle}" in env and "PERIPHERAL_AUDIO=local" in env
    prof = json.loads((tmp_path / "xdg" / "nova-cabin" / "pi.json").read_text())
    assert prof["url"] == "https://192.0.2.10:8770" and prof["cert_sha256"] == "AA:BB"
    assert prof["python"] == "3.12" and ctx.state["paired_at"] == prof["paired_at"]


def test_f455_skip_ok_and_missing_cmake(tmp_path):
    assert setup.step_f455(make_ctx(tmp_path)).status == "skip"
    f = base_facts(devices={"f455": True}, rsid={"dir": "/opt/rsid/lib", "py": "3.12"})
    ctx = make_ctx(tmp_path, facts=f, remote=FakeRemote(facts=f))
    assert setup.step_f455(ctx).status == "ok" and ctx.state["f455_lib"] == "/opt/rsid/lib"
    f = base_facts(devices={"f455": True}, pkgs={}, tools={"uv": True})
    res = setup.step_f455(make_ctx(tmp_path, facts=f, remote=FakeRemote(facts=f)))
    assert res.status == "warn" and "terminal" in res.fix


def test_f455_sdk_test_uses_real_loader(tmp_path):
    f = base_facts(devices={"f455": True}, rsid={"dir": "/opt/rsid/lib", "py": "3.12"})
    ctx = make_ctx(tmp_path, facts=f, remote=FakeRemote(facts=f))
    setup.step_f455(ctx)
    cmd = ctx.remote.run_cmds()[0]
    assert "DRIVEOS_F455_LIB=/opt/rsid/lib" in cmd and "load_sdk()" in cmd and "rsid_py" not in cmd


def test_f455_builds_when_cmake_in_tools(tmp_path):
    f = base_facts(devices={"f455": True}, tools={"uv": True, "cmake": "/usr/bin/cmake"})
    ctx = make_ctx(tmp_path, facts=f, remote=FakeRemote(facts=f), dry_run=True)
    assert setup.step_f455(ctx).status == "skip"


def test_service_health_poll_fails_on_http_error(tmp_path):
    ctx = make_ctx(tmp_path)
    setup.step_service(ctx)
    assert any("curl -fsk" in c for c in ctx.remote.run_cmds())


def test_service_dry_run_with_foreign_holder(tmp_path):
    holder = {"pid": 4242, "cmdline": "python old.py", "ours": False}
    asked = []
    ctx = make_ctx(tmp_path, facts=base_facts(port_8770=holder), dry_run=True,
                   ask=lambda q: asked.append(q) or True)
    res = setup.step_service(ctx)
    assert res.status == "skip" and "PID 4242" in res.detail
    assert asked == [] and not any("kill" in c for c in ctx.remote.run_cmds())


def test_service_fails_without_home(tmp_path):
    res = setup.step_service(make_ctx(tmp_path, facts=base_facts(home="")))
    assert res.status == "fail" and "home directory" in res.detail


def test_hub_dry_run_touches_nothing(tmp_path, monkeypatch):
    ctx, _ = hub_ctx(tmp_path, monkeypatch, "AA:BB")
    ctx.opts.dry_run = True
    trusted = []
    monkeypatch.setattr(setup, "trust_cert_pem", lambda pem: trusted.append(pem))
    res = setup.step_hub(ctx)
    assert res.status == "skip" and trusted == []
    assert ctx.remote.calls == [] and not (tmp_path / ".env").exists()


def test_hub_brackets_ipv6_host(tmp_path, monkeypatch):
    ctx, _ = hub_ctx(tmp_path, monkeypatch, "AA:BB")
    ctx.opts.via = "2001:db8::10"
    seen = []
    monkeypatch.setattr(setup, "fetch_server_cert_pem", lambda h, p: seen.append(h) or (PEM, "AA:BB"))
    setup.step_hub(ctx)
    assert seen == ["[2001:db8::10]"]
    assert "PERIPHERAL_URL=https://[2001:db8::10]:8770" in (tmp_path / ".env").read_text()


def fake_check_module(monkeypatch, statuses):
    mod = types.ModuleType("cabin.pihost.check")
    calls = []
    mod.run_checks = lambda prof, remote, *, env_file, capture_frame: calls.append((prof, env_file)) or [
        types.SimpleNamespace(status=s) for s in statuses]
    mod.render = lambda checks: f"rendered {len(checks)}"
    monkeypatch.setitem(sys.modules, "cabin.pihost.check", mod)
    return calls


def test_check_skips_when_module_absent(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "cabin.pihost.check", None)
    res = setup.step_check(make_ctx(tmp_path))
    assert res.status == "skip" and "nova pi check" in res.detail


def test_check_runs_and_summarises(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    setup.profile.save(setup.profile.PiProfile(ssh_target="pi.example"))
    calls = fake_check_module(monkeypatch, ["ok", "warn", "fail", "fail"])
    ctx = make_ctx(tmp_path)
    res = setup.step_check(ctx)
    assert res.status == "fail" and res.detail == "4 checks: 2 fail, 1 warn"
    assert ctx.lines == ["rendered 4"] and calls[0][1] == ctx.opts.env_file
    fake_check_module(monkeypatch, ["ok", "warn"])
    assert setup.step_check(make_ctx(tmp_path)).status == "warn"


def test_check_skips_without_profile_or_in_dry_run(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    fake_check_module(monkeypatch, ["ok"])
    res = setup.step_check(make_ctx(tmp_path))
    assert res.status == "skip" and res.detail == "no paired profile"
    assert setup.step_check(make_ctx(tmp_path, dry_run=True)).status == "skip"


# ---- final fix wave ----

def _matching_deps_ctx(tmp_path, monkeypatch):
    ctx = deps_ctx(tmp_path, monkeypatch)
    ctx.state["deps_hash"] = setup.deps_hash("fastapi\n", setup.export_constraints(tmp_path),
                                            setup.driveos_requirement(tmp_path))
    return ctx


def test_deps_installs_after_venv_recreated(tmp_path, monkeypatch):
    ctx = _matching_deps_ctx(tmp_path, monkeypatch)
    ctx.notes["venv_new"] = True
    assert setup.step_deps(ctx).status == "done"
    assert len(ctx.remote.run_cmds()) == 4


def test_deps_installs_when_smoke_fails_despite_hash(tmp_path, monkeypatch):
    ctx = _matching_deps_ctx(tmp_path, monkeypatch)
    ctx.remote.answers = {"import cabin.peripherals.daemon": Result(1, "", "ModuleNotFoundError")}
    res = setup.step_deps(ctx)
    assert res.status == "fail"
    assert any("-r requirements/peripheral.in" in c for c in ctx.remote.run_cmds())


def test_deps_installs_when_smoke_fails_then_passes(tmp_path, monkeypatch):
    ctx = _matching_deps_ctx(tmp_path, monkeypatch)
    results = iter([Result(1, "", "no module")])
    orig = ctx.remote.run

    def run(cmd, **kw):
        first = next(results, None)
        if first is not None:
            ctx.remote.calls.append(("run", cmd))
            return first
        return orig(cmd, **kw)

    ctx.remote.run = run
    assert setup.step_deps(ctx).status == "done"
    assert len([c for c in ctx.remote.run_cmds() if "uv pip install" in c]) == 3


def test_venv_creation_sets_venv_new(tmp_path):
    f = base_facts(installs=[{"path": CLONE, "commit": "abc", "venv_python": "3.11.2"}])
    ctx = make_ctx(tmp_path, facts=f, remote=FakeRemote(facts=f))
    assert setup.step_venv(ctx).status == "done" and ctx.notes["venv_new"] is True
    ctx = make_ctx(tmp_path, facts=f, remote=FakeRemote(facts=f), dry_run=True)
    setup.step_venv(ctx)
    assert "venv_new" not in ctx.notes


def test_hub_saves_empty_ref_without_operator_ref(tmp_path, monkeypatch):
    ctx, _ = hub_ctx(tmp_path, monkeypatch, "AA:BB")
    ctx.state["commit"] = "abc1234"
    saved = []
    monkeypatch.setattr(setup.profile, "save", lambda p, *a: saved.append(p))
    assert setup.step_hub(ctx).status == "done"
    assert saved[0].ref == ""


def test_service_fails_when_listener_is_not_the_unit(tmp_path):
    remote = FakeRemote(answers={"show -p MainPID": Result(0, "999\n", "")})
    res = setup.step_service(make_ctx(tmp_path, remote=remote))
    assert res.status == "fail" and "not the listener" in res.detail
    assert "nova pi logs" in res.fix
    remote = FakeRemote(answers={"show -p MainPID": Result(0, "0\n", "")})
    assert setup.step_service(make_ctx(tmp_path, remote=remote)).status == "fail"


def test_deps_hash_changes_with_driveos_line():
    assert setup.deps_hash("a", "b", "driveos @ git+x@1") != setup.deps_hash("a", "b", "driveos @ git+x@2")


def test_f455_dry_run_with_rsid_skips_without_loading(tmp_path):
    f = base_facts(devices={"f455": True}, rsid={"dir": "/opt/rsid/lib", "py": "3.12"})
    ctx = make_ctx(tmp_path, facts=f, remote=FakeRemote(facts=f), dry_run=True)
    res = setup.step_f455(ctx)
    assert res.status == "skip" and "after the dependencies install" in res.detail
    assert ctx.remote.run_cmds() == []


def test_f455_build_keeps_checkout_under_home(tmp_path):
    f = base_facts(devices={"f455": True}, tools={"uv": True, "cmake": "/usr/bin/cmake"})
    ctx = make_ctx(tmp_path, facts=f, remote=FakeRemote(facts=f))
    setup.step_f455(ctx)
    assert "RSID_REPO=/home/pi/.nova/RealSenseID" in ctx.remote.run_cmds()[0]


def test_service_keeps_f455_lib_from_saved_state(tmp_path):
    f = base_facts(state={"f455_lib": "/opt/rsid/lib"})
    ctx = make_ctx(tmp_path, facts=f, remote=FakeRemote(facts=f))
    setup.step_service(ctx)
    unit = next(c for c in ctx.remote.kinds("write_file") if c[1].endswith(".service"))
    assert "DRIVEOS_F455_LIB=/opt/rsid/lib" in unit[2]


def test_connect_creates_key_when_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "_ssh_identity_exists", lambda *_: False)
    monkeypatch.setattr(setup, "_ssh_login", lambda target: ("pi", "pi.example"))
    ran = []
    monkeypatch.setattr(setup.subprocess, "run",
                        lambda cmd, **kw: ran.append(cmd) or types.SimpleNamespace(returncode=0))
    remote = FakeRemote(reachable=False)
    asked = []
    ctx = make_ctx(tmp_path, remote=remote, ask=lambda q: asked.append(q) or True)
    setup.step_connect(ctx)
    assert "Create an ssh key for this computer?" in asked[0]
    assert ran[0][:4] == ["ssh-keygen", "-t", "ed25519", "-N"]
    assert ran[1][0] == "ssh-copy-id" and "StrictHostKeyChecking=ask" in ran[1]


def test_connect_without_key_and_tty_fails_with_keygen_fix(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "_ssh_identity_exists", lambda *_: False)
    res = setup.step_connect(make_ctx(tmp_path, remote=FakeRemote(reachable=False), tty=False))
    assert res.status == "fail" and res.fix.startswith("ssh-keygen -t ed25519")
    assert "nova pi setup pi.example" in res.fix


def test_root_warns_to_reboot_when_groups_added(tmp_path):
    f = base_facts(groups=["video"])
    remote = FakeRemote(facts=f)
    res = setup.step_root(make_ctx(tmp_path, remote, facts=f))
    assert res.status == "warn" and "reboot the Pi" in res.fix
    assert setup.step_root(make_ctx(tmp_path)).status == "ok"


def test_config_fails_when_vault_secret_unusable(tmp_path, monkeypatch):
    ctx = config_ctx(tmp_path, monkeypatch)
    monkeypatch.setattr(setup, "_vault_secret", lambda env_file: "short")
    res = setup.step_config(ctx)
    assert res.status == "fail" and "vault is unusable" in res.detail
    assert "cabin.vault set SESSION_TOKEN_SECRET" in res.fix
    assert not (tmp_path / ".env").read_text().strip()


def test_config_regenerates_cert_when_via_address_missing(tmp_path, monkeypatch):
    ctx = config_ctx(tmp_path, monkeypatch, env_text=f"SESSION_TOKEN_SECRET={SECRET}\n",
                     cert={"exists": True, "sans": ["IP:192.0.2.10", "IP:100.64.0.10", "DNS:pi.local"]})
    ctx.opts.via = "198.51.100.7"
    setup.step_config(ctx)
    scripts = ctx.remote.kinds("run_script")
    assert scripts and "IP:198.51.100.7" in scripts[0][1]
    ctx = config_ctx(tmp_path, monkeypatch, env_text=f"SESSION_TOKEN_SECRET={SECRET}\n",
                     cert={"exists": True, "sans": ["IP:192.0.2.10", "IP:100.64.0.10", "DNS:pi.local"]})
    ctx.opts.via = "pi.lan"
    setup.step_config(ctx)
    assert "DNS:pi.lan" in ctx.remote.kinds("run_script")[0][1]


def test_save_state_sets_installed_at(tmp_path):
    ctx = make_ctx(tmp_path)
    ctx.state["commit"] = "abc"
    ctx.save_state()
    body = json.loads(ctx.remote.kinds("write_file")[0][2])
    assert isinstance(body["installed_at"], float) and body["commit"] == "abc"


def test_connect_reports_network_failure_not_missing_key(tmp_path, monkeypatch):
    def no_key_check(*_):
        raise AssertionError("key check must not run when the Pi is off the network")

    monkeypatch.setattr(setup, "_ssh_identity_exists", no_key_check)
    remote = FakeRemote(reachable=False, answers={
        "true": Result(255, "", "ssh: connect to host 192.0.2.10 port 22: No route to host\n")})
    res = setup.step_connect(make_ctx(tmp_path, remote, tty=True))
    assert res.status == "fail" and "not reachable on the network" in res.detail
    assert "No route to host" in res.detail and "power the Pi on" in res.fix


def test_connect_reports_sshd_refusal_and_does_not_copy_the_key(tmp_path, monkeypatch):
    def must_not_run(*_args, **_kw):
        raise AssertionError("no key check or ssh-copy-id while sshd is refusing this computer")

    monkeypatch.setattr(setup, "_ssh_identity_exists", must_not_run)
    monkeypatch.setattr(setup.subprocess, "run", must_not_run)
    remote = FakeRemote(reachable=False, answers={
        "true": Result(255, "", "kex_exchange_identification: read: Connection reset by peer\n"
                                "Connection reset by 192.0.2.10 port 22\n")})
    res = setup.step_connect(make_ctx(tmp_path, remote, tty=True, ask=lambda q: True))
    assert res.status == "fail" and "closed the connection before login" in res.detail
    assert "wait a minute" in res.fix


def test_connect_reuses_the_failed_check_instead_of_a_second_ssh(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "_ssh_identity_exists", lambda *_: True)
    remote = FakeRemote(reachable=False)
    remote.last_check = Result(255, "", "ssh: connect to host 192.0.2.10 port 22: No route to host\n")
    res = setup.step_connect(make_ctx(tmp_path, remote, tty=True))
    assert res.status == "fail" and "No route to host" in res.detail
    assert ("run", "true") not in remote.calls


def test_remote_reachable_keeps_the_check_result():
    def runner(argv, **kw):
        return subprocess.CompletedProcess(argv, 255, "", "Permission denied (publickey).\n")

    remote = Remote("pi.example", runner=runner)
    assert remote.reachable() is False
    assert remote.last_check.rc == 255 and "Permission denied" in remote.last_check.err


def test_ssh_identity_found_through_configured_identity_file(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / ".ssh").mkdir()
    (tmp_path / ".ssh" / "custom_ed25519").write_text("key")

    def fake_run(argv, **kwargs):
        if argv[0] == "ssh-add":
            return subprocess.CompletedProcess(argv, 1, b"", b"")
        return subprocess.CompletedProcess(argv, 0, "user pi\nidentityfile ~/.ssh/custom_ed25519\n", "")

    monkeypatch.setattr(setup.subprocess, "run", fake_run)
    assert setup._ssh_identity_exists("pi.example") is True
    (tmp_path / ".ssh" / "custom_ed25519").unlink()
    assert setup._ssh_identity_exists("pi.example") is False


def test_connect_names_the_login_and_warns_when_the_user_is_guessed(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "_ssh_identity_exists", lambda *_: True)
    monkeypatch.setattr(setup, "_ssh_login", lambda target: ("hubuser", "192.0.2.10"))
    monkeypatch.setattr(setup, "_local_user", lambda: "hubuser")
    monkeypatch.setattr(setup.subprocess, "run", lambda cmd, **kw: types.SimpleNamespace(returncode=1))
    asked = []
    ctx = make_ctx(tmp_path, FakeRemote(reachable=False), ask=lambda q: asked.append(q) or True)
    res = setup.step_connect(ctx)
    assert "hubuser@192.0.2.10" in asked[0]
    assert any("no Pi user given" in line for line in ctx.lines)
    assert res.status == "fail" and "<pi-user>@192.0.2.10" in res.fix


def test_connect_with_explicit_user_has_no_guess_note(tmp_path, monkeypatch):
    monkeypatch.setattr(setup, "_ssh_identity_exists", lambda *_: True)
    monkeypatch.setattr(setup, "_ssh_login", lambda target: ("pi", "192.0.2.10"))
    monkeypatch.setattr(setup, "_local_user", lambda: "hubuser")
    monkeypatch.setattr(setup.subprocess, "run", lambda cmd, **kw: types.SimpleNamespace(returncode=0))
    ctx = make_ctx(tmp_path, FakeRemote(reachable=False), ask=lambda q: True, target="pi@192.0.2.10")
    setup.step_connect(ctx)
    assert not any("no Pi user given" in line for line in ctx.lines)


def test_pi_cli_turns_ctrl_c_into_exit_130(monkeypatch, capsys):
    from cabin.pihost import cli as pi_cli

    def interrupted(argv, *, env_file):
        raise KeyboardInterrupt

    monkeypatch.setattr(pi_cli, "_main", interrupted)
    assert pi_cli.main(["status"], env_file=Path("unused.env")) == 130
    assert "interrupted" in capsys.readouterr().out


def test_local_mirror_only_copies_peripheral_sources(tmp_path):
    allowed = {"cabin/cli.py", "cabin/peripherals/daemon.py", "requirements/peripheral.in",
               "pyproject.toml", "setup.sh"}
    for name in allowed | {".env.bak", ".docs/private.md", "cabin/.scratch/private.py",
                           "debug.log", "vault.key", "private.pem"}:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("fixture")
    (tmp_path / "cabin/link.py").symlink_to(tmp_path / "vault.key")
    ctx = make_ctx(tmp_path, source="local")
    assert setup.step_code(ctx).status == "done"
    assert set(ctx.remote.kinds("rsync_files")[0][1]) == allowed
