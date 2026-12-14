"""The single ssh transport used by every `nova pi` step."""
from __future__ import annotations

import os
import shlex
import subprocess
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

PREAMBLE = 'export PATH="$HOME/.local/bin:$PATH"; '


@dataclass
class Result:
    rc: int
    out: str
    err: str

    @property
    def ok(self) -> bool:
        return self.rc == 0


def remote_path(path: str) -> str:
    """Quote a remote path for bash, expanding a leading `~/` to `"$HOME"/`."""
    if path == "~":
        return '"$HOME"'
    if path.startswith("~/"):
        return '"$HOME"/' + shlex.quote(path[2:])
    return shlex.quote(path)


class Remote:
    def __init__(
        self,
        target: str,
        *,
        runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
        control_dir: Path | None = None,
        interactive_runner: Callable[[list[str]], int] | None = None,
    ) -> None:
        self.target = target
        self._runner = runner
        self._control_dir = Path(control_dir) if control_dir else Path(
            os.environ.get("XDG_RUNTIME_DIR") or tempfile.gettempdir())
        self._interactive_runner = interactive_runner
        self.last_check: Result | None = None

    def _options(self, *, batch: bool = True) -> list[str]:
        opts = ["-o", "BatchMode=yes"] if batch else []
        opts += [
            "-o", "ConnectTimeout=8",
            "-o", "ClearAllForwardings=yes",
            "-o", "ControlMaster=auto",
            "-o", f"ControlPath={self._control_dir}/nova-%C",
            "-o", "ControlPersist=60",
        ]
        return opts

    def ssh_argv(self, *, batch: bool = True, tty: bool = False) -> list[str]:
        return ["ssh", *self._options(batch=batch), *(["-t"] if tty else []), self.target]

    def _exec(self, argv: list[str], *, input: str | None, timeout: float) -> Result:
        kwargs: dict = {"input": input} if input is not None else {"stdin": subprocess.DEVNULL}
        try:
            done = self._runner(argv, text=True, capture_output=True, timeout=timeout, **kwargs)
        except subprocess.TimeoutExpired:
            return Result(124, "", f"timeout after {timeout:g}s")
        except FileNotFoundError:
            return Result(127, "", f"{argv[0]}: command not found")
        return Result(done.returncode, done.stdout or "", done.stderr or "")

    def run(self, cmd: str, *, input: str | None = None, timeout: float = 60) -> Result:
        remote_cmd = "bash -c " + shlex.quote(PREAMBLE + cmd)
        return self._exec([*self.ssh_argv(), remote_cmd], input=input, timeout=timeout)

    def run_script(self, script: str, *args: str, timeout: float = 120) -> Result:
        quoted = " ".join(shlex.quote(a) for a in args)
        return self.run(f"bash -s -- {quoted}".rstrip(), input=script, timeout=timeout)

    def run_python(self, code: str, *args: str, python: str = "python3", timeout: float = 60) -> Result:
        quoted = " ".join(shlex.quote(a) for a in args)
        return self.run(f"{shlex.quote(python)} - {quoted}".rstrip(), input=code, timeout=timeout)

    def read_file(self, path: str) -> str | None:
        res = self.run(f"cat {remote_path(path)}")
        return res.out if res.ok else None

    def write_file(self, path: str, text: str, mode: int = 0o600) -> Result:
        p = remote_path(path)
        cmd = (f'umask 077; mkdir -p "$(dirname {p})"; '
               f"cat > {p}.tmp && chmod {mode:o} {p}.tmp && mv {p}.tmp {p}")
        return self.run(cmd, input=text)

    def copy_from(self, remote_path_: str, local_path: Path, timeout: float = 120) -> Result:
        argv = ["scp", "-q", *self._options(), f"{self.target}:{remote_path_}", str(local_path)]
        return self._exec(argv, input=None, timeout=timeout)

    def rsync_files(self, local_root: Path, rel_paths: list[str], remote_dir: str,
                    timeout: float = 600) -> Result:
        ssh_cmd = shlex.join(["ssh", *self._options()])
        argv = ["rsync", "-a", "--from0", "--files-from=-",
                "--exclude", ".env", "--exclude", ".env.vault",
                "-e", ssh_cmd, f"{str(local_root).rstrip('/')}/", f"{self.target}:{remote_dir.rstrip('/')}/"]
        return self._exec(argv, input="\0".join(rel_paths), timeout=timeout)

    def interactive(self, cmd: str) -> int:
        argv = [*self.ssh_argv(batch=False, tty=True), "bash -c " + shlex.quote(PREAMBLE + cmd)]
        if self._interactive_runner is not None:
            return self._interactive_runner(argv)
        return subprocess.call(argv)

    def reachable(self) -> bool:
        self.last_check = self.run("true", timeout=10)
        return self.last_check.ok

    def ssh_hostname(self) -> str:
        res = self._exec(["ssh", "-G", self.target], input=None, timeout=10)
        for line in res.out.splitlines():
            key, _, value = line.partition(" ")
            if key.lower() == "hostname":
                return value.strip()
        return self.target
