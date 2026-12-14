"""The hub's record of the one paired Pi."""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path


@dataclass
class PiProfile:
    ssh_target: str
    home: str = "~/.nova"
    port: int = 8770
    addresses: dict = field(default_factory=dict)
    url: str = ""
    cert_sha256: str = ""
    source: str = "git"
    ref: str = ""
    python: str = ""
    paired_at: float = 0.0


def default_path() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "nova-cabin" / "pi.json"


def load(path: Path | None = None) -> PiProfile | None:
    path = path or default_path()
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("ssh_target"), str):
        return None
    known = {f.name for f in fields(PiProfile)}
    try:
        return PiProfile(**{k: v for k, v in data.items() if k in known})
    except TypeError:
        return None


def save(p: PiProfile, path: Path | None = None) -> Path:
    path = path or default_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(json.dumps(asdict(p), indent=2, sort_keys=True) + "\n")
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path
