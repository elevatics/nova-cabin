"""Session store: every turn of a conversation, persisted as provider-neutral rows.

One row is one assistant step (text, the tool calls it made, their results, the
cards it showed) or one user message. Loading rebuilds an OpenAI-format message
list with tool-call ids renumbered, so the same conversation continues on any
provider, and the list never starts on an orphan tool message.
"""
from __future__ import annotations

import contextlib
import json
import logging
import re
import sqlite3
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .compaction import estimate_tokens

log = logging.getLogger("memory.store")

DEFAULT_BUDGET_TOKENS = 3500
EMBED_DIM = 256
_WORD_RE = re.compile(r"[A-Za-z0-9_]+")


def truncate_normalize_mrl(vec: Sequence[float], dim: int = EMBED_DIM) -> bytes:
    """Slice Matryoshka (MRL) prefix ``dim`` floats, L2-normalize as float32, and pack as bytes."""
    arr = np.asarray(vec, dtype=np.float32).ravel()
    if arr.size == 0:
        return b""
    sliced = arr[:dim].astype(np.float32, copy=True)
    norm = float(np.linalg.norm(sliced))
    if norm > 0.0:
        sliced /= norm
    return sliced.tobytes()


def embed_text_256(embedder: Any, text: str) -> bytes | None:
    """Compute a 256-dim MRL vector via ``embedder.embed_query``, returning ``None`` offline."""
    if embedder is None or not (text or "").strip():
        return None
    try:
        vec = embedder.embed_query(text)
    except Exception as exc:  # noqa: BLE001
        log.debug("memory embedding unavailable; falling back to lexical: %s", exc)
        return None
    packed = truncate_normalize_mrl(vec, EMBED_DIM)
    return packed or None


def _cosine_from_blob(q_vec: np.ndarray | None, blob: bytes | None) -> float:
    if q_vec is None or not blob:
        return 0.0
    v = np.frombuffer(blob, dtype=np.float32)
    n = min(q_vec.size, v.size)
    if n == 0:
        return 0.0
    sim = float(np.dot(q_vec[:n], v[:n]))
    return max(0.0, sim)


def _fts_query(query: str) -> str:
    tokens = _WORD_RE.findall(query or "")
    if not tokens:
        return ""
    return " OR ".join(f'"{t}"' for t in tokens[:16])


@dataclass
class Session:
    id: int
    driver_id: str
    started_at: float
    updated_at: float


class SessionStore:
    def __init__(self, path: str | Path | None = None) -> None:
        if path is None:
            from .profile import default_db_path
            path = default_db_path()
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._tx() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("CREATE TABLE IF NOT EXISTS sessions ("
                       "id INTEGER PRIMARY KEY AUTOINCREMENT, driver_id TEXT NOT NULL, "
                       "started_at REAL NOT NULL, updated_at REAL NOT NULL, "
                       "summary TEXT NOT NULL DEFAULT '', summary_upto INTEGER NOT NULL DEFAULT 0)")
            db.execute("CREATE TABLE IF NOT EXISTS turns ("
                       "id INTEGER PRIMARY KEY AUTOINCREMENT, session_id INTEGER NOT NULL, "
                       "turn_no INTEGER NOT NULL, role TEXT NOT NULL, text TEXT, "
                       "tool_calls TEXT NOT NULL DEFAULT '[]', tool_results TEXT NOT NULL DEFAULT '[]', "
                       "cards TEXT NOT NULL DEFAULT '[]', ts REAL NOT NULL)")
            db.execute("CREATE INDEX IF NOT EXISTS turns_session ON turns(session_id, id)")
            db.execute(
                "CREATE TABLE IF NOT EXISTS mem_cells ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "driver_id TEXT NOT NULL, "
                "kind TEXT NOT NULL DEFAULT 'fact', "
                "subject TEXT NOT NULL DEFAULT '', "
                "content TEXT NOT NULL, "
                "valid_until REAL, "
                "superseded_by INTEGER, "
                "embedding BLOB, "
                "created_at REAL NOT NULL, "
                "updated_at REAL NOT NULL)"
            )
            db.execute("CREATE INDEX IF NOT EXISTS mem_cells_driver_subject ON mem_cells(driver_id, kind, subject)")
            db.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS mem_cells_fts "
                "USING fts5(content, subject, kind, content='mem_cells', content_rowid='id')"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS mem_scenes ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "driver_id TEXT NOT NULL, "
                "theme TEXT NOT NULL, "
                "summary TEXT NOT NULL, "
                "cell_ids TEXT NOT NULL DEFAULT '[]', "
                "version INTEGER NOT NULL DEFAULT 1, "
                "active INTEGER NOT NULL DEFAULT 1, "
                "embedding BLOB, "
                "created_at REAL NOT NULL, "
                "updated_at REAL NOT NULL)"
            )
            db.execute("CREATE INDEX IF NOT EXISTS mem_scenes_driver_theme ON mem_scenes(driver_id, theme, active)")
            db.execute(
                "CREATE TABLE IF NOT EXISTS mem_edges ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "driver_id TEXT NOT NULL, "
                "src TEXT NOT NULL, "
                "rel TEXT NOT NULL, "
                "dst TEXT NOT NULL, "
                "weight REAL NOT NULL DEFAULT 1.0, "
                "cell_id INTEGER, "
                "valid_until REAL, "
                "created_at REAL NOT NULL)"
            )
            db.execute("CREATE INDEX IF NOT EXISTS mem_edges_driver_src ON mem_edges(driver_id, src)")
            db.execute("CREATE INDEX IF NOT EXISTS mem_edges_driver_dst ON mem_edges(driver_id, dst)")
            db.execute(
                "CREATE TABLE IF NOT EXISTS mem_meta ("
                "driver_id TEXT PRIMARY KEY, "
                "epoch INTEGER NOT NULL DEFAULT 0, "
                "updated_at REAL NOT NULL)"
            )

    @contextlib.contextmanager
    def _tx(self):
        with contextlib.closing(sqlite3.connect(self.path)) as db, db:
            db.execute("PRAGMA synchronous=NORMAL")
            yield db

    # ── sessions ─────────────────────────────────────────────────
    def open_session(self, driver_id: str) -> Session:
        now = time.time()
        with self._tx() as db:
            cur = db.execute("INSERT INTO sessions (driver_id, started_at, updated_at) VALUES (?,?,?)",
                             (driver_id, now, now))
            return Session(cur.lastrowid, driver_id, now, now)

    def last_session(self, driver_id: str) -> Session | None:
        with self._tx() as db:
            row = db.execute("SELECT id, driver_id, started_at, updated_at FROM sessions "
                             "WHERE driver_id=? ORDER BY id DESC LIMIT 1", (driver_id,)).fetchone()
        return Session(*row) if row else None

    # ── turns ────────────────────────────────────────────────────
    def record_turn(self, session_id: int, role: str, text: str | None, tool_calls: list | None = None,
                    tool_results: list | None = None, cards: list | None = None) -> int:
        now = time.time()
        with self._tx() as db:
            n = db.execute("SELECT COALESCE(MAX(turn_no), 0) FROM turns WHERE session_id=?",
                           (session_id,)).fetchone()[0]
            if role == "user":
                n += 1
            cur = db.execute(
                "INSERT INTO turns (session_id, turn_no, role, text, tool_calls, tool_results, cards, ts) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (session_id, n, role, text, json.dumps(tool_calls or [], ensure_ascii=False),
                 json.dumps(tool_results or [], ensure_ascii=False),
                 json.dumps(cards or [], ensure_ascii=False), now))
            db.execute("UPDATE sessions SET updated_at=? WHERE id=?", (now, session_id))
            return cur.lastrowid

    def record_rows(self, session_id: int, rows: list[dict]) -> None:
        """Insert several rows of one turn in a single transaction."""
        if not rows:
            return
        now = time.time()
        with self._tx() as db:
            if not db.execute("SELECT 1 FROM sessions WHERE id=?", (session_id,)).fetchone():
                return                                   # the session was purged; drop the stale write
            n = db.execute("SELECT COALESCE(MAX(turn_no), 0) FROM turns WHERE session_id=?",
                           (session_id,)).fetchone()[0]
            for r in rows:
                if r["role"] == "user":
                    n += 1
                db.execute(
                    "INSERT INTO turns (session_id, turn_no, role, text, tool_calls, tool_results, cards, ts) "
                    "VALUES (?,?,?,?,?,?,?,?)",
                    (session_id, n, r["role"], r.get("text"),
                     json.dumps(r.get("tool_calls") or [], ensure_ascii=False),
                     json.dumps(r.get("tool_results") or [], ensure_ascii=False),
                     json.dumps(r.get("cards") or [], ensure_ascii=False), now))
            db.execute("UPDATE sessions SET updated_at=? WHERE id=?", (now, session_id))

    def purge(self, driver_id: str) -> int:
        """Delete every stored turn, summary, and 3-layer memory row for ``driver_id``."""
        with self._tx() as db:
            ids = [r[0] for r in db.execute("SELECT id FROM sessions WHERE driver_id=?", (driver_id,))]
            for sid in ids:
                db.execute("DELETE FROM turns WHERE session_id=?", (sid,))
            db.execute("DELETE FROM sessions WHERE driver_id=?", (driver_id,))
            cell_rows = db.execute(
                "SELECT id, content, subject, kind FROM mem_cells WHERE driver_id=?",
                (driver_id,),
            ).fetchall()
            for cid, content, subject, kind in cell_rows:
                db.execute(
                    "INSERT INTO mem_cells_fts(mem_cells_fts, rowid, content, subject, kind) "
                    "VALUES ('delete', ?, ?, ?, ?)",
                    (cid, content, subject, kind),
                )
            db.execute("DELETE FROM mem_cells WHERE driver_id=?", (driver_id,))
            db.execute("DELETE FROM mem_scenes WHERE driver_id=?", (driver_id,))
            db.execute("DELETE FROM mem_edges WHERE driver_id=?", (driver_id,))
            self._bump_epoch_tx(db, driver_id)
            return db.execute("SELECT COALESCE(MAX(id),0) FROM turns").fetchone()[0]

    @staticmethod
    def _bump_epoch_tx(db, driver_id: str) -> int:
        now = time.time()
        row = db.execute("SELECT epoch FROM mem_meta WHERE driver_id=?", (driver_id,)).fetchone()
        new_epoch = (int(row[0]) + 1) if row else 1
        db.execute(
            "INSERT OR REPLACE INTO mem_meta (driver_id, epoch, updated_at) VALUES (?,?,?)",
            (driver_id, new_epoch, now),
        )
        return new_epoch

    def get_epoch(self, driver_id: str) -> int:
        with self._tx() as db:
            row = db.execute("SELECT epoch FROM mem_meta WHERE driver_id=?", (driver_id,)).fetchone()
        return int(row[0]) if row else 0

    def bump_epoch(self, driver_id: str) -> int:
        with self._tx() as db:
            return self._bump_epoch_tx(db, driver_id)

    def list_active_cells(
        self,
        driver_id: str,
        *,
        kinds: Sequence[str] | None = None,
        include_expired: bool = False,
        now: float | None = None,
    ) -> list[dict[str, Any]]:
        ts = time.time() if now is None else float(now)
        ttl_sql = "" if include_expired else " AND (valid_until IS NULL OR valid_until > ?)"
        params: list[Any] = [driver_id]
        if not include_expired:
            params.append(ts)
        kind_sql = ""
        if kinds:
            clean_kinds = [str(k).strip() for k in kinds if str(k).strip()]
            if clean_kinds:
                placeholders = ",".join("?" for _ in clean_kinds)
                kind_sql = f" AND kind IN ({placeholders})"
                params.extend(clean_kinds)
        with self._tx() as db:
            rows = db.execute(
                "SELECT id, kind, subject, content, valid_until, created_at, updated_at "
                f"FROM mem_cells WHERE driver_id=? AND superseded_by IS NULL{ttl_sql}{kind_sql} "
                "ORDER BY id ASC",
                params,
            ).fetchall()
        return [
            {
                "id": int(r[0]),
                "kind": r[1],
                "subject": r[2],
                "content": r[3],
                "valid_until": r[4],
                "created_at": r[5],
                "updated_at": r[6],
            }
            for r in rows
        ]

    def forget_cells(
        self,
        driver_id: str,
        query: str = "",
        *,
        forget_all: bool = False,
        now: float | None = None,
    ) -> list[dict[str, Any]]:
        """Supersede matching active ``mem_cells`` (``superseded_by=-1``) and remove them from FTS5."""
        ts = time.time() if now is None else float(now)
        needle = (query or "").strip().lower()
        tokens = [t.lower() for t in _WORD_RE.findall(needle) if len(t) >= 2]
        if not forget_all and not needle:
            return []
        with self._tx() as db:
            rows = db.execute(
                "SELECT id, kind, subject, content FROM mem_cells WHERE driver_id=? AND superseded_by IS NULL",
                (driver_id,),
            ).fetchall()
            matched: list[dict[str, Any]] = []
            for cid, kind, subject, content in rows:
                hay = f"{subject} {content}".lower()
                if forget_all or needle in hay or (tokens and all(tok in hay for tok in tokens)):
                    matched.append({"id": int(cid), "kind": kind, "subject": subject, "content": content})
            for item in matched:
                db.execute(
                    "UPDATE mem_cells SET superseded_by=-1, updated_at=? WHERE id=?",
                    (ts, item["id"]),
                )
                db.execute(
                    "INSERT INTO mem_cells_fts(mem_cells_fts, rowid, content, subject, kind) "
                    "VALUES ('delete', ?, ?, ?, ?)",
                    (item["id"], item["content"], item["subject"], item["kind"]),
                )
            return matched

    def prune_scenes_older_than(self, driver_id: str, theme_prefix: str, cutoff_ts: float) -> int:
        with self._tx() as db:
            cur = db.execute(
                "DELETE FROM mem_scenes WHERE driver_id=? AND theme LIKE ? AND updated_at < ?",
                (driver_id, f"{theme_prefix}%", float(cutoff_ts)),
            )
            return int(cur.rowcount or 0)

    # ── 3-layer EverMemOS-inspired memory (cells / scenes / edges) ──
    def add_cell(
        self,
        driver_id: str,
        content: str,
        *,
        kind: str = "fact",
        subject: str = "",
        valid_until: float | None = None,
        supersede_subject: bool = True,
        embedder: Any = None,
        now: float | None = None,
    ) -> int:
        """Insert an atomic memory cell with FTS5 indexing, optional TTL, and 256-d MRL vector."""
        ts = time.time() if now is None else float(now)
        text = str(content or "").strip()
        subj = str(subject or "").strip()
        k = str(kind or "fact").strip() or "fact"
        emb = embed_text_256(embedder, f"{subj}: {text}" if subj else text)
        with self._tx() as db:
            cur = db.execute(
                "INSERT INTO mem_cells (driver_id, kind, subject, content, valid_until, superseded_by, embedding, "
                "created_at, updated_at) VALUES (?,?,?,?,?,NULL,?,?,?)",
                (driver_id, k, subj, text, valid_until, emb, ts, ts),
            )
            new_id = int(cur.lastrowid)
            db.execute(
                "INSERT INTO mem_cells_fts(rowid, content, subject, kind) VALUES (?,?,?,?)",
                (new_id, text, subj, k),
            )
            if subj and supersede_subject:
                db.execute(
                    "UPDATE mem_cells SET superseded_by=?, updated_at=? "
                    "WHERE driver_id=? AND kind=? AND subject=? AND id<>? AND superseded_by IS NULL",
                    (new_id, ts, driver_id, k, subj, new_id),
                )
            return new_id

    def consolidate_scene(
        self,
        driver_id: str,
        theme: str,
        summary: str,
        *,
        cell_ids: Sequence[int] | None = None,
        embedder: Any = None,
        now: float | None = None,
    ) -> int:
        """Store a consolidated thematic summary, superseding prior active scenes for ``theme``."""
        ts = time.time() if now is None else float(now)
        th = str(theme or "").strip() or "general"
        sm = str(summary or "").strip()
        emb = embed_text_256(embedder, f"{th}: {sm}")
        with self._tx() as db:
            max_ver = db.execute(
                "SELECT COALESCE(MAX(version), 0) FROM mem_scenes WHERE driver_id=? AND theme=?",
                (driver_id, th),
            ).fetchone()[0]
            db.execute(
                "UPDATE mem_scenes SET active=0, updated_at=? WHERE driver_id=? AND theme=? AND active=1",
                (ts, driver_id, th),
            )
            cur = db.execute(
                "INSERT INTO mem_scenes (driver_id, theme, summary, cell_ids, version, active, embedding, "
                "created_at, updated_at) VALUES (?,?,?,?,?,1,?,?,?)",
                (driver_id, th, sm, json.dumps(list(cell_ids or [])), int(max_ver) + 1, emb, ts, ts),
            )
            return int(cur.lastrowid)

    def add_edge(
        self,
        driver_id: str,
        src: str,
        rel: str,
        dst: str,
        *,
        weight: float = 1.0,
        cell_id: int | None = None,
        valid_until: float | None = None,
        now: float | None = None,
    ) -> int:
        """Insert a lightweight entity-relation triple into ``mem_edges``."""
        ts = time.time() if now is None else float(now)
        with self._tx() as db:
            cur = db.execute(
                "INSERT INTO mem_edges (driver_id, src, rel, dst, weight, cell_id, valid_until, created_at) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (driver_id, src.strip(), rel.strip(), dst.strip(), float(weight), cell_id, valid_until, ts),
            )
            return int(cur.lastrowid)

    def recall(
        self,
        driver_id: str,
        query: str,
        *,
        limit: int = 5,
        embedder: Any = None,
        now: float | None = None,
        include_expired: bool = False,
    ) -> dict[str, list[dict[str, Any]]]:
        """Hybrid FTS5 + 256-d cosine recall across active ``mem_cells``, ``mem_scenes``, and ``mem_edges``."""
        ts = time.time() if now is None else float(now)
        q_blob = embed_text_256(embedder, query)
        q_vec = np.frombuffer(q_blob, dtype=np.float32) if q_blob else None
        fts_expr = _fts_query(query)
        q_tokens = {t.lower() for t in _WORD_RE.findall(query or "")}

        ttl_sql = "" if include_expired else " AND (c.valid_until IS NULL OR c.valid_until > ?)"
        ttl_params: tuple[Any, ...] = () if include_expired else (ts,)

        lex_scores: dict[int, float] = {}
        with self._tx() as db:
            if fts_expr:
                fts_rows = db.execute(
                    "SELECT c.id, bm25(mem_cells_fts) AS rank "
                    "FROM mem_cells_fts JOIN mem_cells c ON c.id = mem_cells_fts.rowid "
                    f"WHERE mem_cells_fts MATCH ? AND c.driver_id=? AND c.superseded_by IS NULL{ttl_sql} "
                    "ORDER BY rank LIMIT ?",
                    (fts_expr, driver_id, *ttl_params, max(20, limit * 4)),
                ).fetchall()
                for cid, bm25_val in fts_rows:
                    rel_pos = max(0.0, -float(bm25_val))
                    lex_scores[int(cid)] = (rel_pos / (1.0 + rel_pos)) if rel_pos > 0 else 0.1

            cell_rows = db.execute(
                "SELECT c.id, c.kind, c.subject, c.content, c.valid_until, c.embedding, c.created_at "
                f"FROM mem_cells c WHERE c.driver_id=? AND c.superseded_by IS NULL{ttl_sql}",
                (driver_id, *ttl_params),
            ).fetchall()
            scene_rows = db.execute(
                "SELECT id, theme, summary, cell_ids, version, embedding, updated_at "
                "FROM mem_scenes WHERE driver_id=? AND active=1",
                (driver_id,),
            ).fetchall()
            edge_rows = db.execute(
                "SELECT id, src, rel, dst, weight, cell_id, valid_until "
                "FROM mem_edges WHERE driver_id=? AND (? OR valid_until IS NULL OR valid_until > ?) "
                "ORDER BY weight DESC, id DESC",
                (driver_id, 1 if include_expired else 0, ts),
            ).fetchall()

        scored_cells: list[dict[str, Any]] = []
        for cid, kind, subject, content, valid_until, emb_blob, created_at in cell_rows:
            lex = lex_scores.get(int(cid), 0.0)
            cos = _cosine_from_blob(q_vec, emb_blob)
            score = (0.65 * cos + 0.35 * lex) if q_vec is not None else lex
            if q_vec is None and not fts_expr:
                score = 1.0
            if score <= 0.0 and (q_vec is not None or fts_expr):
                continue
            scored_cells.append({
                "id": int(cid),
                "kind": kind,
                "subject": subject,
                "content": content,
                "valid_until": valid_until,
                "created_at": created_at,
                "lexical_score": round(lex, 4),
                "cosine_score": round(cos, 4),
                "score": round(score, 4),
            })
        scored_cells.sort(key=lambda r: (r["score"], r["id"]), reverse=True)
        top_cells = scored_cells[:limit]

        scored_scenes: list[dict[str, Any]] = []
        for sid, theme, summary, cell_ids_json, version, emb_blob, updated_at in scene_rows:
            words = {t.lower() for t in _WORD_RE.findall(f"{theme} {summary}")}
            overlap = (len(q_tokens & words) / len(q_tokens)) if q_tokens else 1.0
            cos = _cosine_from_blob(q_vec, emb_blob)
            score = (0.65 * cos + 0.35 * overlap) if q_vec is not None else overlap
            if score <= 0.0 and q_tokens:
                continue
            scored_scenes.append({
                "id": int(sid),
                "theme": theme,
                "summary": summary,
                "cell_ids": json.loads(cell_ids_json or "[]"),
                "version": int(version),
                "updated_at": updated_at,
                "score": round(score, 4),
            })
        scored_scenes.sort(key=lambda r: (r["score"], r["id"]), reverse=True)
        top_scenes = scored_scenes[:limit]

        recalled_ids = {c["id"] for c in top_cells}
        recalled_subjects = {c["subject"].lower() for c in top_cells if c.get("subject")}
        matched_edges: list[dict[str, Any]] = []
        for eid, src, rel, dst, weight, cell_id, valid_until in edge_rows:
            blob_low = f"{src} {rel} {dst}".lower()
            cell_hit = cell_id in recalled_ids if cell_id is not None else False
            subj_hit = src.lower() in recalled_subjects or dst.lower() in recalled_subjects
            tok_hit = any(tok in blob_low for tok in q_tokens) if q_tokens else True
            if cell_hit or subj_hit or tok_hit:
                matched_edges.append({
                    "id": int(eid),
                    "src": src,
                    "rel": rel,
                    "dst": dst,
                    "weight": float(weight),
                    "cell_id": cell_id,
                    "valid_until": valid_until,
                })
        return {
            "cells": top_cells,
            "scenes": top_scenes,
            "edges": matched_edges[:limit],
        }

    def max_turn_id(self, session_id: int | None = None) -> int:
        with self._tx() as db:
            if session_id is None:
                return db.execute("SELECT COALESCE(MAX(id),0) FROM turns").fetchone()[0]
            return db.execute("SELECT COALESCE(MAX(id),0) FROM turns WHERE session_id=?",
                              (session_id,)).fetchone()[0]

    def session_count(self) -> int:
        with self._tx() as db:
            return db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]

    def user_turn_count(self, session_id: int) -> int:
        with self._tx() as db:
            return db.execute("SELECT COUNT(*) FROM turns WHERE session_id=? AND role='user'",
                              (session_id,)).fetchone()[0]

    def set_summary(self, session_id: int, summary: str, upto_turn: int) -> None:
        with self._tx() as db:
            db.execute("UPDATE sessions SET summary=?, summary_upto=? WHERE id=?",
                       (summary, max(0, upto_turn), session_id))

    def summary(self, session_id: int) -> str:
        with self._tx() as db:
            row = db.execute("SELECT summary FROM sessions WHERE id=?", (session_id,)).fetchone()
        return row[0] if row else ""

    def texts_since(self, session_id: int, after_id: int = 0) -> list[dict]:
        """User and assistant text rows after `after_id`, for profile mining."""
        with self._tx() as db:
            rows = db.execute("SELECT id, role, text, ts FROM turns WHERE session_id=? AND id>? "
                              "AND role IN ('user','assistant') AND text IS NOT NULL AND text<>'' ORDER BY id",
                              (session_id, after_id)).fetchall()
        return [{"turn_id": i, "role": r, "content": t, "ts": ts} for i, r, t, ts in rows]

    def load_messages(self, session_id: int, budget_tokens: int = DEFAULT_BUDGET_TOKENS,
                      max_turns: int = 0) -> list[dict]:
        """Replay a session; ``max_turns`` > 0 keeps only the last that many user turns, cut on a user message."""
        with self._tx() as db:
            upto = db.execute("SELECT summary_upto FROM sessions WHERE id=?", (session_id,)).fetchone()
            rows = db.execute("SELECT turn_no, role, text, tool_calls, tool_results FROM turns "
                              "WHERE session_id=? AND turn_no>? ORDER BY id",
                              (session_id, upto[0] if upto else 0)).fetchall()
        messages: list[dict] = []
        counter = 0
        for _no, role, text, calls_json, results_json in rows:
            calls, results = json.loads(calls_json), {r.get("id"): r for r in json.loads(results_json)}
            if role != "assistant" or not calls:
                if role in ("user", "assistant"):
                    messages.append({"role": role, "content": text or ""})
                continue
            if any(c.get("id") not in results for c in calls):          # interrupted before every result landed
                if text:
                    messages.append({"role": "assistant", "content": text})
                continue
            renamed = []
            for c in calls:
                counter += 1
                renamed.append((f"call_{counter}", c))
            messages.append({"role": "assistant", "content": text or None, "tool_calls": [
                {"id": new, "type": "function",
                 "function": {"name": c.get("name", ""), "arguments": c.get("arguments") or "{}"}}
                for new, c in renamed]})
            for new, c in renamed:
                messages.append({"role": "tool", "tool_call_id": new,
                                 "content": results[c["id"]].get("content", "")})
        if max_turns > 0:
            messages = _last_turns(messages, max_turns)
        return _fit(messages, budget_tokens)


def _last_turns(messages: list[dict], n: int) -> list[dict]:
    """The last ``n`` user turns with their replies and tool exchanges, starting on a user message."""
    starts = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    return messages[starts[-n]:] if len(starts) > n else messages


def _fit(messages: list[dict], budget_tokens: int) -> list[dict]:
    """Drop the oldest whole turns until the list fits; always start on a user message."""
    while messages and messages[0].get("role") != "user":
        messages.pop(0)
    while messages and estimate_tokens(messages) > budget_tokens:
        nxt = next((i for i, m in enumerate(messages) if i > 0 and m.get("role") == "user"), None)
        if nxt is None:
            break
        del messages[:nxt]
    return messages
