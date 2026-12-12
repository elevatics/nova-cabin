"""Vehicle Knowledge Library: owner's manuals, diagnostics, and DTC error-code retrieval.

Chunks ``.md``, ``.txt``, ``.json`` (DTC/error tables), and optional ``.pdf`` documents with
heading awareness, deduplicates by SHA-256 content hash, and performs hybrid SQLite FTS5 +
256-d ``embeddinggemma-2`` MRL cosine search.
"""
from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import logging
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

import numpy as np

from .store import _cosine_from_blob, _fts_query, embed_text_256

log = logging.getLogger("memory.knowledge")

DEFAULT_CHUNK_CHARS = 1600
DEFAULT_OVERLAP_CHARS = 240
SUPPORTED_EXTS = frozenset({".md", ".markdown", ".txt", ".json", ".pdf"})
_HEADING_RE = re.compile(r"^\s{0,3}(#{1,4})\s+(.+?)\s*$")


def default_knowledge_db_path() -> Path:
    from cabin.wallet import data_dir

    return data_dir() / "knowledge.db"


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _extract_text_from_file(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in (".md", ".markdown", ".txt"):
        return path.read_text(encoding="utf-8", errors="replace")
    if ext == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            lines: list[str] = []
            for k, v in data.items():
                if isinstance(v, dict):
                    desc = " — ".join(f"{sk}: {sv}" for sk, sv in v.items())
                    lines.append(f"## {k}\n{desc}")
                else:
                    lines.append(f"## {k}\n{v}")
            return "\n\n".join(lines)
        if isinstance(data, list):
            lines = []
            for item in data:
                if isinstance(item, dict):
                    code = item.get("code") or item.get("dtc") or item.get("id") or item.get("title") or "Entry"
                    rest = " | ".join(f"{k}: {v}" for k, v in item.items() if k not in ("code", "dtc", "id", "title"))
                    lines.append(f"## {code}\n{rest}")
                else:
                    lines.append(str(item))
            return "\n\n".join(lines)
        return json.dumps(data, ensure_ascii=False, indent=2)
    if ext == ".pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("pypdf is required to ingest PDF manuals") from exc
        reader = PdfReader(str(path))
        pages = [f"## Page {i + 1}\n{(page.extract_text() or '').strip()}" for i, page in enumerate(reader.pages)]
        return "\n\n".join(p for p in pages if p.strip())
    raise ValueError(f"Unsupported knowledge file extension: {ext}")


def chunk_document(
    text: str,
    *,
    doc_title: str = "",
    max_chars: int = DEFAULT_CHUNK_CHARS,
    overlap_chars: int = DEFAULT_OVERLAP_CHARS,
) -> list[dict[str, str]]:
    """Split text into heading-aware chunks with bounded character overlap."""
    sections: list[tuple[str, list[str]]] = []
    cur_heading = doc_title or "General"
    cur_lines: list[str] = []

    for line in (text or "").splitlines():
        m = _HEADING_RE.match(line)
        if m:
            if cur_lines:
                sections.append((cur_heading, cur_lines))
                cur_lines = []
            cur_heading = m.group(2).strip()[:120] or cur_heading
        else:
            cur_lines.append(line)
    if cur_lines:
        sections.append((cur_heading, cur_lines))

    chunks: list[dict[str, str]] = []
    for heading, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        if len(body) <= max_chars:
            chunks.append({"heading": heading, "content": body})
            continue
        start = 0
        while start < len(body):
            end = min(len(body), start + max_chars)
            if end < len(body):
                nl = body.rfind("\n", start + max_chars // 2, end)
                sp = body.rfind(" ", start + max_chars // 2, end)
                split_at = nl if nl > start else (sp if sp > start else end)
                end = split_at
            piece = body[start:end].strip()
            if piece:
                chunks.append({"heading": heading, "content": piece})
            if end >= len(body):
                break
            start = max(end - overlap_chars, start + 1)
    return chunks


class KnowledgeLibrary:
    """SQLite FTS5 + 256-d MRL vector knowledge library for vehicle manuals & DTC codes."""

    def __init__(self, path: str | Path | None = None, *, embedder: Any = None) -> None:
        self.path = Path(path) if path is not None else default_knowledge_db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.embedder = embedder
        with self._tx() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute(
                "CREATE TABLE IF NOT EXISTS knowledge_docs ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "source_path TEXT UNIQUE NOT NULL, "
                "title TEXT NOT NULL, "
                "category TEXT NOT NULL DEFAULT 'manual', "
                "sha256 TEXT NOT NULL, "
                "chunk_count INTEGER NOT NULL DEFAULT 0, "
                "updated_at REAL NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS knowledge_chunks ("
                "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "doc_id INTEGER NOT NULL, "
                "chunk_idx INTEGER NOT NULL, "
                "heading TEXT NOT NULL DEFAULT '', "
                "category TEXT NOT NULL DEFAULT 'manual', "
                "content TEXT NOT NULL, "
                "embedding BLOB, "
                "created_at REAL NOT NULL)"
            )
            db.execute("CREATE INDEX IF NOT EXISTS knowledge_chunks_doc ON knowledge_chunks(doc_id, chunk_idx)")
            db.execute(
                "CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_chunks_fts "
                "USING fts5(content, heading, category, content='knowledge_chunks', content_rowid='id')"
            )

    @contextlib.contextmanager
    def _tx(self):
        with contextlib.closing(sqlite3.connect(self.path)) as db, db:
            db.execute("PRAGMA synchronous=NORMAL")
            yield db

    def ingest_file(
        self,
        path: str | Path,
        *,
        category: str = "manual",
        title: str | None = None,
        embedder: Any = None,
    ) -> dict[str, Any]:
        file_path = Path(path).expanduser().resolve()
        if not file_path.is_file():
            raise FileNotFoundError(f"Knowledge file not found: {file_path}")
        raw_bytes = file_path.read_bytes()
        digest = _sha256_bytes(raw_bytes)
        cat = (category or "manual").strip().lower() or "manual"
        doc_title = (title or file_path.stem.replace("_", " ").replace("-", " ")).strip() or file_path.name
        emb_model = embedder if embedder is not None else self.embedder

        with self._tx() as db:
            existing = db.execute(
                "SELECT id, sha256, chunk_count FROM knowledge_docs WHERE source_path=?",
                (str(file_path),),
            ).fetchone()
            if existing and existing[1] == digest:
                return {"source": str(file_path), "title": doc_title, "chunks": int(existing[2]), "skipped": True}

        text = _extract_text_from_file(file_path)
        chunks = chunk_document(text, doc_title=doc_title)
        now = time.time()
        embedded_chunks = [
            (
                idx,
                c["heading"],
                c["content"],
                embed_text_256(emb_model, f"{c['heading']}: {c['content']}"),
            )
            for idx, c in enumerate(chunks)
        ]

        with self._tx() as db:
            if existing:
                doc_id = int(existing[0])
                old_rows = db.execute(
                    "SELECT id, content, heading, category FROM knowledge_chunks WHERE doc_id=?",
                    (doc_id,),
                ).fetchall()
                for cid, old_c, old_h, old_cat in old_rows:
                    db.execute(
                        "INSERT INTO knowledge_chunks_fts(knowledge_chunks_fts, rowid, content, heading, category) "
                        "VALUES ('delete', ?, ?, ?, ?)",
                        (cid, old_c, old_h, old_cat),
                    )
                db.execute("DELETE FROM knowledge_chunks WHERE doc_id=?", (doc_id,))
                db.execute(
                    "UPDATE knowledge_docs SET title=?, category=?, sha256=?, chunk_count=?, updated_at=? WHERE id=?",
                    (doc_title, cat, digest, len(embedded_chunks), now, doc_id),
                )
            else:
                cur = db.execute(
                    "INSERT INTO knowledge_docs (source_path, title, category, sha256, chunk_count, updated_at) "
                    "VALUES (?,?,?,?,?,?)",
                    (str(file_path), doc_title, cat, digest, len(embedded_chunks), now),
                )
                doc_id = int(cur.lastrowid)

            for idx, heading, content, emb in embedded_chunks:
                cur = db.execute(
                    "INSERT INTO knowledge_chunks (doc_id, chunk_idx, heading, category, content, embedding, created_at) "
                    "VALUES (?,?,?,?,?,?,?)",
                    (doc_id, idx, heading, cat, content, emb, now),
                )
                cid = int(cur.lastrowid)
                db.execute(
                    "INSERT INTO knowledge_chunks_fts(rowid, content, heading, category) VALUES (?,?,?,?)",
                    (cid, content, heading, cat),
                )

        return {"source": str(file_path), "title": doc_title, "chunks": len(embedded_chunks), "skipped": False}

    def ingest_dir(
        self,
        directory: str | Path,
        *,
        category: str = "manual",
        embedder: Any = None,
    ) -> list[dict[str, Any]]:
        root = Path(directory).expanduser()
        if not root.is_dir():
            return []
        results: list[dict[str, Any]] = []
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix.lower() in SUPPORTED_EXTS:
                try:
                    results.append(self.ingest_file(p, category=category, embedder=embedder))
                except Exception as exc:  # noqa: BLE001
                    log.warning("knowledge ingest failed for %s: %s", p, exc)
        return results

    def search(
        self,
        query: str,
        *,
        category: str = "",
        limit: int = 5,
        embedder: Any = None,
    ) -> list[dict[str, Any]]:
        q = (query or "").strip()
        if not q:
            return []
        emb_model = embedder if embedder is not None else self.embedder
        q_blob = embed_text_256(emb_model, q)
        q_vec = np.frombuffer(q_blob, dtype=np.float32) if q_blob else None
        fts_expr = _fts_query(q)
        cat = (category or "").strip().lower()

        lex_scores: dict[int, float] = {}
        with self._tx() as db:
            if fts_expr:
                cat_sql = " AND c.category=?" if cat else ""
                cat_params: tuple[Any, ...] = (cat,) if cat else ()
                fts_rows = db.execute(
                    "SELECT c.id, bm25(knowledge_chunks_fts) AS rank "
                    "FROM knowledge_chunks_fts JOIN knowledge_chunks c ON c.id = knowledge_chunks_fts.rowid "
                    f"WHERE knowledge_chunks_fts MATCH ?{cat_sql} ORDER BY rank LIMIT ?",
                    (fts_expr, *cat_params, max(20, limit * 4)),
                ).fetchall()
                for cid, bm25_val in fts_rows:
                    rel_pos = max(0.0, -float(bm25_val))
                    lex_scores[int(cid)] = (rel_pos / (1.0 + rel_pos)) if rel_pos > 0 else 0.1

            where = " WHERE c.category=?" if cat else ""
            params: tuple[Any, ...] = (cat,) if cat else ()
            rows = db.execute(
                "SELECT c.id, d.title, d.source_path, c.heading, c.category, c.content, c.embedding "
                f"FROM knowledge_chunks c JOIN knowledge_docs d ON d.id = c.doc_id{where}",
                params,
            ).fetchall()

        scored: list[dict[str, Any]] = []
        for cid, title, src, heading, c_cat, content, emb_blob in rows:
            lex = lex_scores.get(int(cid), 0.0)
            cos = _cosine_from_blob(q_vec, emb_blob)
            score = (0.60 * cos + 0.40 * lex) if q_vec is not None else lex
            if score <= 0.0:
                continue
            scored.append({
                "id": int(cid),
                "title": title,
                "heading": heading,
                "category": c_cat,
                "source": Path(src).name,
                "content": content,
                "score": round(score, 4),
            })
        scored.sort(key=lambda r: (r["score"], r["id"]), reverse=True)
        return scored[: max(1, int(limit))]

    def stats(self) -> dict[str, int]:
        with self._tx() as db:
            docs = db.execute("SELECT COUNT(*) FROM knowledge_docs").fetchone()[0]
            chunks = db.execute("SELECT COUNT(*) FROM knowledge_chunks").fetchone()[0]
        return {"docs": int(docs), "chunks": int(chunks)}


KNOWLEDGE_TOOL_SCHEMA: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "knowledge_search",
        "description": (
            "Search the vehicle owner's manual, diagnostics guide, and OBD-II/EV DTC error code library."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Error code (e.g. P0A80), warning light, or vehicle feature"},
                "category": {"type": "string", "description": "Optional filter: manual | diagnostics | dtc"},
                "limit": {"type": "integer", "description": "Max chunks to return (default 4)"},
            },
            "required": ["query"],
        },
    },
}


def install_knowledge_tools(engine, kb: KnowledgeLibrary) -> None:
    """Register ``knowledge_search`` onto ``engine.tools`` (idempotent)."""
    tools = getattr(engine, "tools", None)
    if tools is None or not hasattr(tools, "extend"):
        return
    if getattr(tools, "_knowledge_tools_installed", False):
        return

    async def knowledge_search(query: str = "", category: str = "", limit: int = 4):
        hits = await asyncio.to_thread(
            kb.search,
            query,
            category=category,
            limit=max(1, min(10, int(limit or 4))),
        )
        return {"query": query, "hits": hits}, None, None

    tools.extend(
        [KNOWLEDGE_TOOL_SCHEMA],
        {"knowledge_search": knowledge_search},
        {"knowledge_search": "Checking vehicle manual"},
    )
    tools._knowledge_tools_installed = True


def make_deep_knowledge_tools(engine) -> list:
    """Build LangChain ``StructuredTool`` for ``vss-vehicle`` / Deep Coordinator subagents."""
    from langchain_core.tools import StructuredTool

    async def knowledge_search(query: str, category: str = "", limit: int = 4) -> str:
        """Search the vehicle owner's manual, diagnostics guide, and OBD-II/EV DTC error code library."""
        kb = getattr(engine, "knowledge", None)
        if kb is None:
            return json.dumps({"query": query, "hits": []})
        hits = await asyncio.to_thread(kb.search, query, category=category, limit=limit)
        return json.dumps({"query": query, "hits": hits}, ensure_ascii=False)

    return [StructuredTool.from_function(coroutine=knowledge_search, name="knowledge_search")]


__all__ = [
    "KnowledgeLibrary",
    "chunk_document",
    "default_knowledge_db_path",
    "install_knowledge_tools",
    "make_deep_knowledge_tools",
]
