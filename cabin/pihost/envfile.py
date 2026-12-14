"""Upsert keys in a `.env` file, keeping comments, other lines and the file mode."""
from __future__ import annotations

import os
import re
import tempfile
import time
from collections.abc import Callable
from pathlib import Path


def _backup_path(path: Path, now: Callable[[], float]) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(now()))
    cand = path.with_name(f"{path.name}.bak-{stamp}")
    n = 0
    while cand.exists():
        n += 1
        cand = path.with_name(f"{path.name}.bak-{stamp}-{n}")
    return cand


def _write_private(target: Path, text: str, mode: int) -> None:
    fd, tmp = tempfile.mkstemp(dir=target.parent, prefix=target.name + ".")
    try:
        with os.fdopen(fd, "w") as fh:
            fh.write(text)
        os.chmod(tmp, mode)
        os.replace(tmp, target)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def upsert(path: Path, values: dict[str, str], *, now: Callable[[], float] = time.time) -> list[str]:
    """Set each key; return the keys whose value changed. Writes only on change."""
    for key, val in values.items():
        if "\n" in val or "\r" in val:
            raise ValueError(f"value for {key} contains a newline")
    exists = path.exists()
    old_text = path.read_text() if exists else ""
    lines = old_text.splitlines()
    changed: list[str] = []
    for key, val in values.items():
        pat = re.compile(rf"^{re.escape(key)}=(.*?)(\s+#.*)?$")
        for i, line in enumerate(lines):
            m = pat.match(line)
            if not m:
                continue
            if m.group(1) != val:
                lines[i] = f"{key}={val}{m.group(2) or ''}"
                changed.append(key)
            break
        else:
            lines.append(f"{key}={val}")
            changed.append(key)
    if not changed:
        return []
    mode = (path.stat().st_mode & 0o777) if exists else 0o600
    if exists:
        bak = _backup_path(path, now)
        _write_private(bak, old_text, 0o600)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_private(path, "\n".join(lines) + "\n", mode)
    return changed
