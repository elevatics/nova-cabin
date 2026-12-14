import os
import subprocess
from pathlib import Path

from cabin.pihost.remote import Remote, Result, remote_path


class FakeRunner:
    def __init__(self, rc=0, out="", err=""):
        self.calls = []
        self.rc, self.out, self.err = rc, out, err

    def __call__(self, argv, **kw):
        self.calls.append((list(argv), kw))
        return subprocess.CompletedProcess(argv, self.rc, self.out, self.err)


def make(runner=None, **kw):
    runner = runner or FakeRunner()
    return Remote("pi.example", runner=runner, control_dir=Path("/ctl"), **kw), runner


def test_ssh_argv_has_safety_options():
    argv = make()[0].ssh_argv()
    assert argv[0] == "ssh"
    for opt in ("BatchMode=yes", "ClearAllForwardings=yes", "ControlMaster=auto"):
        assert opt in argv
    assert "ControlPath=/ctl/nova-%C" in argv
    assert argv[-1] == "pi.example"
    assert "-t" not in argv
    assert make()[0].ssh_argv(tty=True)[-2:] == ["-t", "pi.example"]


def test_run_wraps_in_bash_with_local_bin_path():
    remote, runner = make()
    res = remote.run("echo hi")
    argv, kw = runner.calls[0]
    assert argv[-1].startswith("bash -c ")
    assert ".local/bin" in argv[-1]
    assert kw["text"] is True and kw["capture_output"] is True
    assert res == Result(0, "", "") and res.ok


def test_write_file_sends_text_on_stdin_not_argv():
    remote, runner = make()
    remote.write_file("~/.nova/config/daemon.env", "SESSION_TOKEN_SECRET=s3cr3t\n")
    argv, kw = runner.calls[0]
    assert not any("s3cr3t" in a for a in argv)
    assert "s3cr3t" in kw["input"]
    assert "umask 077" in argv[-1] and "chmod 600" in argv[-1]


def test_rsync_excludes_env_and_vault():
    remote, runner = make()
    remote.rsync_files(Path("/src"), ["a.py", "b/c.py"], "~/.nova/nova-cabin")
    argv, kw = runner.calls[0]
    assert argv[0] == "rsync"
    for pair in (["--exclude", ".env"], ["--exclude", ".env.vault"]):
        assert any(argv[j:j + 2] == pair for j in range(len(argv) - 1))
    assert kw["input"] == "a.py\0b/c.py"
    assert "BatchMode=yes" in argv[argv.index("-e") + 1]
    assert argv[-1].startswith("pi.example:")


def test_read_file_missing_returns_none():
    remote, _ = make(FakeRunner(rc=1))
    assert remote.read_file("~/x") is None
    remote, _ = make(FakeRunner(out="data"))
    assert remote.read_file("~/x") == "data"


def test_remote_path_expands_home():
    assert remote_path("~/.nova/x") == '"$HOME"/.nova/x'
    assert remote_path("/etc/x") == "/etc/x"


def test_interactive_drops_batchmode_keeps_clearforwardings():
    seen = []
    remote, _ = make(interactive_runner=lambda argv: seen.append(argv) or 7)
    assert remote.interactive("sudo true") == 7
    argv = seen[0]
    assert "BatchMode=yes" not in argv
    assert "ClearAllForwardings=yes" in argv and "-t" in argv


def test_timeout_and_missing_ssh_become_results():
    def boom(argv, **kw):
        raise subprocess.TimeoutExpired(argv, 5)
    res = Remote("pi.example", runner=boom, control_dir=Path("/c")).run("x", timeout=5)
    assert res.rc == 124 and "timeout" in res.err

    def missing(argv, **kw):
        raise FileNotFoundError
    assert Remote("pi.example", runner=missing, control_dir=Path("/c")).run("x").rc == 127


def test_ssh_hostname_and_reachable():
    remote, runner = make(FakeRunner(out="user u\nhostname 100.64.0.10\nport 22\n"))
    assert remote.ssh_hostname() == "100.64.0.10"
    assert runner.calls[0][0] == ["ssh", "-G", "pi.example"]
    assert remote.reachable()


def test_run_quoting_roundtrip(tmp_path):
    remote, runner = make()
    remote.run("printf '%s\\n' \"it's\" \"$HOME\"; echo \"a b\"\necho done")
    last = runner.calls[0][0][-1]
    env = {**os.environ, "HOME": str(tmp_path)}
    done = subprocess.run(["sh", "-c", last], env=env, capture_output=True, text=True)
    assert done.stdout.splitlines() == ["it's", str(tmp_path), "a b", "done"]


def test_stdin_is_devnull_without_input():
    remote, runner = make()
    remote.run("true")
    assert runner.calls[0][1]["stdin"] == subprocess.DEVNULL
    assert "input" not in runner.calls[0][1]


def test_run_script_sends_script_on_stdin_and_quotes_args():
    remote, runner = make()
    remote.run_script("echo $1", "x", "y z")
    argv, kw = runner.calls[0]
    assert kw["input"] == "echo $1"
    assert argv[-1].startswith("bash -c ")
    assert _unwrap(argv[-1]).endswith("bash -s -- x 'y z'")


def _unwrap(cmd):
    import shlex
    return shlex.split(cmd)[2]


def test_copy_from_uses_scp_with_safety_options():
    remote, runner = make()
    remote.copy_from("~/.nova/x", Path("/tmp/x"))
    argv = runner.calls[0][0]
    assert argv[0] == "scp"
    assert "ClearAllForwardings=yes" in argv
