"""Hybrid Markdown + SQLite/MRL memory sync inspired by ``qwen-audio-agent``.

Maintains per-driver human-editable Markdown files alongside ``SessionStore``:
- ``USER.md``: interaction preferences, voice style, cabin comfort, units (``kind="user_pref"``)
- ``MEMORY.md``: stable facts, long-term decisions, vehicle notes, snapshots
- ``memory-audit.jsonl``: append-only diagnostics (writes, external edits, forgets, stale discards)
- ``digests/YYYY-MM-DD-session-<id>.md``: optional 90-day ``SESSION_DIGEST`` summaries synced to ``mem_scenes``
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import os
import re
import time
from pathlib import Path
from typing import Any

from .store import SessionStore

log = logging.getLogger("memory.markdown")

USER_KINDS = ("user_pref",)
MEMORY_KINDS = ("fact", "decision", "snapshot")
_BULLET_RE = re.compile(r"^\s*[-*]\s+(?:\[([^\]]+)\]\s+)?(.+?)\s*$")
_INJECTION_WORDS = ("ignore previous", "system prompt", "jailbreak")


def _safe_driver(driver_id: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9_.\-]+", "_", (driver_id or "driver").strip())
    return clean or "driver"


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sanitize_line(text: str) -> str:
    clean = " ".join(str(text or "").split()).strip()
    return clean[:240]


def _parse_user_bullets(text: str) -> list[tuple[str, str, str]]:
    """Return ``(kind, subject, content)`` tuples parsed from ``USER.md``."""
    out: list[tuple[str, str, str]] = []
    for raw in text.splitlines():
        m = _BULLET_RE.match(raw)
        if not m:
            continue
        tag = (m.group(1) or "").strip()
        body = _sanitize_line(m.group(2))
        if not body:
            continue
        out.append(("user_pref", tag, body))
    return out


def _parse_memory_bullets(text: str) -> list[tuple[str, str, str]]:
    """Return ``(kind, subject, content)`` tuples parsed from ``MEMORY.md``."""
    out: list[tuple[str, str, str]] = []
    for raw in text.splitlines():
        m = _BULLET_RE.match(raw)
        if not m:
            continue
        tag = (m.group(1) or "").strip()
        body = _sanitize_line(m.group(2))
        if not body:
            continue
        kind, subject = "fact", tag
        if ":" in tag:
            prefix, rest = tag.split(":", 1)
            if prefix.strip().lower() in MEMORY_KINDS:
                kind = prefix.strip().lower()
                subject = rest.strip()
        elif tag.lower() in MEMORY_KINDS:
            kind = tag.lower()
            subject = ""
        out.append((kind, subject, body))
    return out


class MarkdownMemorySync:
    """Bidirectional sync between human-editable Markdown files and SQLite ``mem_cells``/``mem_scenes``."""

    def __init__(self, store: SessionStore, driver_id: str, *, root_dir: Path | None = None) -> None:
        self.store = store
        self.driver_id = driver_id or "driver"
        self.root = Path(root_dir) if root_dir is not None else (store.path.parent / "memory" / _safe_driver(self.driver_id))
        self.user_path = self.root / "USER.md"
        self.memory_path = self.root / "MEMORY.md"
        self.audit_path = self.root / "memory-audit.jsonl"
        self.digests_dir = self.root / "digests"
        self.snapshots_dir = self.root / "snapshots"
        self._seen_hashes: dict[Path, str] = {}

    def ensure_files(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        if not self.user_path.exists():
            self._render_user_md([])
        if not self.memory_path.exists():
            self._render_memory_md([])

    def log_audit(
        self,
        op: str,
        *,
        source: str = "system",
        file: str = "",
        cell_id: int | None = None,
        epoch: int | None = None,
        status: str = "ok",
        detail: str = "",
    ) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        cur_epoch = self.store.get_epoch(self.driver_id) if epoch is None else epoch
        rec = {
            "ts": round(time.time(), 3),
            "driver_id": self.driver_id,
            "op": op,
            "source": source,
            "file": file,
            "cell_id": cell_id,
            "epoch": cur_epoch,
            "status": status,
            "detail": str(detail)[:240],
        }
        with self.audit_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def _render_user_md(self, cells: list[dict[str, Any]]) -> None:
        lines = [
            "# User Preferences",
            "<!-- Human-editable driver interaction & comfort preferences synced with Nova SQLite MRL memory. -->",
            "",
        ]
        for c in cells:
            subj = str(c.get("subject") or "").strip()
            content = _sanitize_line(c.get("content") or "")
            if not content:
                continue
            lines.append(f"- [{subj}] {content}" if subj else f"- {content}")
        text = "\n".join(lines).rstrip() + "\n"
        _atomic_write(self.user_path, text)
        self._seen_hashes[self.user_path] = _sha256(text)

    def _render_memory_md(self, cells: list[dict[str, Any]]) -> None:
        lines = [
            "# Driver Memory",
            "<!-- Human-editable long-term facts, decisions, and cabin snapshots synced with Nova SQLite MRL memory. -->",
            "",
        ]
        for c in cells:
            kind = str(c.get("kind") or "fact").strip()
            subj = str(c.get("subject") or "").strip()
            content = _sanitize_line(c.get("content") or "")
            if not content:
                continue
            tag = f"{kind}:{subj}" if subj else kind
            lines.append(f"- [{tag}] {content}")
        text = "\n".join(lines).rstrip() + "\n"
        _atomic_write(self.memory_path, text)
        self._seen_hashes[self.memory_path] = _sha256(text)

    def _sync_one_file(
        self,
        path: Path,
        kinds: tuple[str, ...],
        parser,
        *,
        embedder: Any = None,
    ) -> dict[str, int]:
        if not path.exists():
            return {"added": 0, "removed": 0}
        raw = path.read_text(encoding="utf-8")
        digest = _sha256(raw)
        if self._seen_hashes.get(path) == digest:
            return {"added": 0, "removed": 0}

        disk_entries = parser(raw)
        disk_keys = {(k, s, c) for k, s, c in disk_entries}
        active_cells = self.store.list_active_cells(self.driver_id, kinds=kinds)
        db_keys = {(str(c["kind"]), str(c["subject"]), _sanitize_line(c["content"])): c for c in active_cells}

        added = 0
        removed = 0
        for kind, subj, content in disk_entries:
            if (kind, subj, content) not in db_keys:
                cid = self.store.add_cell(
                    self.driver_id,
                    content,
                    kind=kind,
                    subject=subj,
                    supersede_subject=False,
                    embedder=embedder,
                )
                added += 1
                self.log_audit("md_edit_add", source="disk", file=path.name, cell_id=cid, detail=content)

        for key, cell in db_keys.items():
            if key not in disk_keys:
                self.store.forget_cells(self.driver_id, cell["content"])
                removed += 1
                self.log_audit("md_edit_remove", source="disk", file=path.name, cell_id=cell["id"], detail=cell["content"])

        if removed > 0:
            self.store.bump_epoch(self.driver_id)
        self._seen_hashes[path] = digest
        return {"added": added, "removed": removed}

    def sync_from_disk(self, embedder: Any = None) -> dict[str, dict[str, int]]:
        """Reconcile any human edits in ``USER.md`` / ``MEMORY.md`` into SQLite MRL cells."""
        self.ensure_files()
        u_res = self._sync_one_file(self.user_path, USER_KINDS, _parse_user_bullets, embedder=embedder)
        m_res = self._sync_one_file(self.memory_path, MEMORY_KINDS, _parse_memory_bullets, embedder=embedder)
        return {"user": u_res, "memory": m_res}

    def remember(
        self,
        content: str,
        *,
        category: str = "memory",
        subject: str = "",
        ttl_days: float | None = None,
        source: str = "voice",
        embedder: Any = None,
    ) -> dict[str, Any]:
        """Store a new preference/fact/decision/snapshot in SQLite MRL + rewrite Markdown atomically."""
        self.sync_from_disk(embedder=embedder)
        clean = _sanitize_line(content)
        if not clean:
            raise ValueError("Cannot remember empty text")
        cat = (category or "memory").strip().lower()
        kind = "user_pref" if cat in ("user", "user_pref", "preference", "preferences") else (
            cat if cat in MEMORY_KINDS else "fact"
        )
        subj = _sanitize_line(subject)[:48]
        valid_until = (time.time() + float(ttl_days) * 86400.0) if ttl_days and ttl_days > 0 else None

        # Avoid duplicating identical active entry
        existing = self.store.list_active_cells(self.driver_id, kinds=(kind,))
        for c in existing:
            if _sanitize_line(c["content"]).lower() == clean.lower() and str(c["subject"]).lower() == subj.lower():
                return {"cell_id": c["id"], "kind": kind, "subject": subj, "content": clean, "dedup": True}

        cid = self.store.add_cell(
            self.driver_id,
            clean,
            kind=kind,
            subject=subj,
            valid_until=valid_until,
            supersede_subject=bool(subj and kind == "user_pref"),
            embedder=embedder,
        )
        if kind in USER_KINDS:
            self._render_user_md(self.store.list_active_cells(self.driver_id, kinds=USER_KINDS))
            fname = self.user_path.name
        else:
            self._render_memory_md(self.store.list_active_cells(self.driver_id, kinds=MEMORY_KINDS))
            fname = self.memory_path.name
        self.log_audit("remember", source=source, file=fname, cell_id=cid, detail=f"[{subj}] {clean}" if subj else clean)
        return {"cell_id": cid, "kind": kind, "subject": subj, "content": clean, "dedup": False}

    def forget(
        self,
        target: str = "",
        *,
        forget_all: bool = False,
        source: str = "voice",
    ) -> dict[str, Any]:
        """Forget matching entries from SQLite + Markdown immediately and bump ``memory_epoch``."""
        self.ensure_files()
        removed = self.store.forget_cells(self.driver_id, target, forget_all=forget_all)
        new_epoch = self.store.bump_epoch(self.driver_id)
        self._render_user_md(self.store.list_active_cells(self.driver_id, kinds=USER_KINDS))
        self._render_memory_md(self.store.list_active_cells(self.driver_id, kinds=MEMORY_KINDS))
        self.log_audit(
            "forget_all" if forget_all else "forget",
            source=source,
            file="USER.md,MEMORY.md",
            epoch=new_epoch,
            detail=f"removed={len(removed)} target={target[:80]}",
        )
        return {"removed_count": len(removed), "removed": removed, "epoch": new_epoch}

    def write_session_digest(
        self,
        session_id: int,
        summary: str,
        topics: list[str] | None = None,
        *,
        embedder: Any = None,
        retention_days: int = 90,
        now: float | None = None,
    ) -> Path | None:
        """Write a 90-day topic digest Markdown file + embed into ``mem_scenes``."""
        clean_sum = " ".join(str(summary or "").split()).strip()
        if not clean_sum:
            return None
        ts = time.time() if now is None else float(now)
        day = dt.datetime.fromtimestamp(ts, tz=dt.UTC).strftime("%Y-%m-%d")
        self.digests_dir.mkdir(parents=True, exist_ok=True)
        path = self.digests_dir / f"{day}-session-{session_id}.md"
        topic_line = ", ".join(str(t).strip() for t in (topics or []) if str(t).strip())
        body = [f"# Session {session_id} Digest ({day})", ""]
        if topic_line:
            body.append(f"Topics: {topic_line}")
            body.append("")
        body.append(clean_sum)
        _atomic_write(path, "\n".join(body) + "\n")

        theme = f"session_digest:{session_id}"
        scene_id = self.store.consolidate_scene(self.driver_id, theme, clean_sum, embedder=embedder, now=ts)

        # Prune digests older than retention_days
        cutoff = ts - float(retention_days) * 86400.0
        pruned_files = 0
        for p in self.digests_dir.glob("*.md"):
            try:
                if p.stat().st_mtime < cutoff:
                    p.unlink()
                    pruned_files += 1
            except OSError:
                pass
        pruned_scenes = self.store.prune_scenes_older_than(self.driver_id, "session_digest:", cutoff)
        self.log_audit(
            "session_digest",
            source="close",
            file=path.name,
            cell_id=scene_id,
            detail=f"pruned_files={pruned_files} pruned_scenes={pruned_scenes}",
        )
        return path

    def prompt_context(self, *, max_chars: int = 1200) -> str:
        """Build a concise, injection-filtered summary of ``USER.md`` and ``MEMORY.md`` for Talker."""
        u_cells = self.store.list_active_cells(self.driver_id, kinds=USER_KINDS)
        m_cells = self.store.list_active_cells(self.driver_id, kinds=MEMORY_KINDS)
        bits: list[str] = []
        if u_cells:
            u_txt = "; ".join(
                (f"{c['subject']}: {c['content']}" if c.get("subject") else c["content"])
                for c in u_cells[-8:]
                if not any(w in str(c.get("content", "")).lower() for w in _INJECTION_WORDS)
            )
            if u_txt:
                bits.append(f"User preferences (USER.md): {u_txt}")
        if m_cells:
            m_txt = "; ".join(
                (f"{c['subject']}: {c['content']}" if c.get("subject") else c["content"])
                for c in m_cells[-10:]
                if not any(w in str(c.get("content", "")).lower() for w in _INJECTION_WORDS)
            )
            if m_txt:
                bits.append(f"Driver memory (MEMORY.md): {m_txt}")
        joined = "\n".join(bits)
        return joined[:max_chars] if len(joined) > max_chars else joined

    def markdown_texts(self) -> tuple[str, str]:
        self.ensure_files()
        return self.user_path.read_text(encoding="utf-8"), self.memory_path.read_text(encoding="utf-8")
