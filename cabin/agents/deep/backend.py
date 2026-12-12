"""Deep Agents filesystem backend, driver memory store, and strict security permissions."""
from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

from deepagents.backends import (
    CompositeBackend,
    FilesystemBackend,
    StateBackend,
    StoreBackend,
)
from deepagents.backends.utils import create_file_data
from deepagents.middleware.filesystem import FilesystemPermission
from langgraph.store.memory import InMemoryStore

log = logging.getLogger("agents.deep.backend")

SKILLS_DIR = Path(__file__).resolve().parent / "skills"

# Evaluated top-to-bottom (first match wins): secrets and credential stores are unconditionally denied.
DEFAULT_PERMISSIONS: list[FilesystemPermission] = [
    FilesystemPermission(
        operations=["read", "write"],
        paths=["/**/.env*", "/**/*.key", "/**/wallet.enc", "/**/ledger.db*"],
        mode="deny",
    ),
    FilesystemPermission(operations=["write"], paths=["/skills/**"], mode="deny"),
    FilesystemPermission(operations=["read"], paths=["/skills/**"], mode="allow"),
    FilesystemPermission(
        operations=["read", "write"],
        paths=["/memories/**", "/briefs/**", "/workspace/**"],
        mode="allow",
    ),
    FilesystemPermission(operations=["read", "write"], paths=["/**"], mode="deny"),
]


def driver_namespace(pid_getter: Callable[[], str]) -> Callable[[Any], tuple[str, ...]]:
    """Return a namespace factory scoping durable memory strictly to the active driver ``pid``."""

    def _ns(_rt: Any) -> tuple[str, ...]:
        pid = str(pid_getter() or "guest").strip() or "guest"
        return ("driver", pid)

    return _ns


def build_store() -> InMemoryStore:
    """In-process LangGraph store for per-driver memory namespaces."""
    return InMemoryStore()


def build_backend(
    store,
    *,
    skills_dir: Path | None = None,
    briefs_dir: Path | None = None,
    pid_getter: Callable[[], str] = lambda: "guest",
) -> CompositeBackend:
    """Route ``/memories/`` per driver, ``/skills/`` read-only, and ``/briefs/`` to a local briefs root."""
    s_dir = Path(skills_dir or SKILLS_DIR)
    s_dir.mkdir(parents=True, exist_ok=True)
    b_dir = Path(briefs_dir) if briefs_dir is not None else (Path.home() / ".local" / "share" / "nova-cabin" / "briefs")
    b_dir.mkdir(parents=True, exist_ok=True)

    return CompositeBackend(
        default=StateBackend(),
        routes={
            "/memories/": StoreBackend(namespace=driver_namespace(pid_getter), store=store),
            "/skills/": FilesystemBackend(root_dir=s_dir, virtual_mode=True),
            "/briefs/": FilesystemBackend(root_dir=b_dir, virtual_mode=True),
        },
    )


def sync_driver_memory(
    store,
    pid: str,
    profile_text: str,
    *,
    user_md: str = "",
    memory_md: str = "",
) -> None:
    """Seed or refresh ``/AGENTS.md``, ``/USER.md``, and ``/MEMORY.md`` under ``("driver", pid)``."""
    clean_pid = str(pid or "guest").strip() or "guest"
    body = (profile_text or "").strip() or "# Driver Memory\nNo persistent preferences recorded yet.\n"
    store.put(("driver", clean_pid), "/AGENTS.md", create_file_data(body))
    if user_md.strip():
        store.put(("driver", clean_pid), "/USER.md", create_file_data(user_md))
    if memory_md.strip():
        store.put(("driver", clean_pid), "/MEMORY.md", create_file_data(memory_md))
    log.debug("synced AGENTS.md/USER.md/MEMORY.md for pid=%s (%d chars)", clean_pid, len(body))
