"""Opt-in local SQLite App UI Memory for verified shortcuts, stable selectors, and quirks (Task 5)."""
from __future__ import annotations

import re
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from .fs_safety import atomic_write_text
from .privacy_mask import redact_sensitive_text

_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]{2,}")


def _build_fts_query(raw: str) -> str:
    """Turn arbitrary user text into a safe FTS5 prefix OR query (never raises syntax errors)."""
    seen: set[str] = set()
    terms: list[str] = []
    for tok in _FTS_TOKEN_RE.findall(str(raw or "").lower()):
        if tok in seen or tok in ("and", "or", "not", "near"):
            continue
        seen.add(tok)
        terms.append(f'"{tok}"*')
        if len(terms) >= 12:
            break
    return " OR ".join(terms)


@dataclass(frozen=True)
class AppMemoryFact:
    fact_id: int
    app_class: str
    origin: str
    workspace: str
    locale: str
    kind: str  # "shortcut" | "selector" | "quirk"
    key: str
    value: str
    verified: bool
    expires_at: float


class AppMemoryStore:
    """Local SQLite store for verified app UI hints with FTS5/BM25 recall, TTL expiry, and <250-token rendering."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._fts_enabled = False
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path))

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS app_memory (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    app_class TEXT NOT NULL,
                    origin TEXT NOT NULL DEFAULT '',
                    workspace TEXT NOT NULL DEFAULT '',
                    locale TEXT NOT NULL DEFAULT '',
                    kind TEXT NOT NULL,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    verified INTEGER NOT NULL DEFAULT 1,
                    expires_at REAL NOT NULL,
                    UNIQUE(app_class, origin, workspace, locale, kind, key)
                )
                """
            )
            try:
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS app_memory_fts USING fts5(
                        app_class,
                        kind,
                        key,
                        value,
                        content='app_memory',
                        content_rowid='id',
                        tokenize='porter unicode61'
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS app_memory_ai AFTER INSERT ON app_memory BEGIN
                        INSERT INTO app_memory_fts(rowid, app_class, kind, key, value)
                        VALUES (new.id, new.app_class, new.kind, new.key, new.value);
                    END
                    """
                )
                conn.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS app_memory_ad AFTER DELETE ON app_memory BEGIN
                        INSERT INTO app_memory_fts(app_memory_fts, rowid, app_class, kind, key, value)
                        VALUES ('delete', old.id, old.app_class, old.kind, old.key, old.value);
                    END
                    """
                )
                conn.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS app_memory_au AFTER UPDATE ON app_memory BEGIN
                        INSERT INTO app_memory_fts(app_memory_fts, rowid, app_class, kind, key, value)
                        VALUES ('delete', old.id, old.app_class, old.kind, old.key, old.value);
                        INSERT INTO app_memory_fts(rowid, app_class, kind, key, value)
                        VALUES (new.id, new.app_class, new.kind, new.key, new.value);
                    END
                    """
                )
                # Backfill rows from pre-FTS5 databases once if index lags table count.
                n_tbl = conn.execute("SELECT COUNT(*) FROM app_memory").fetchone()[0]
                n_fts = conn.execute("SELECT COUNT(*) FROM app_memory_fts").fetchone()[0]
                if n_tbl != n_fts:
                    conn.execute("INSERT INTO app_memory_fts(app_memory_fts) VALUES('rebuild')")
                self._fts_enabled = True
            except sqlite3.OperationalError:
                self._fts_enabled = False

    def has_fts5(self) -> bool:
        return self._fts_enabled

    def put_verified(
        self,
        *,
        app_class: str,
        kind: str,
        key: str,
        value: str,
        verified: bool = True,
        origin: str = "",
        workspace: str = "",
        locale: str = "",
        ttl_seconds: float = 86400.0 * 14,
    ) -> bool:
        """Store a verified UI hint; unconditionally rejects unverified facts and scrubs secret patterns."""
        if not verified:
            return False
        clean_app = str(app_class or "").strip().lower()
        clean_kind = str(kind or "").strip().lower()
        clean_key = redact_sensitive_text(str(key or "").strip())
        clean_val = redact_sensitive_text(str(value or "").strip())
        if not clean_app or clean_kind not in ("shortcut", "selector", "quirk") or not clean_key or not clean_val:
            return False
        exp = time.time() + max(1.0, float(ttl_seconds))
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO app_memory (app_class, origin, workspace, locale, kind, key, value, verified, expires_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, 1, ?)
                ON CONFLICT(app_class, origin, workspace, locale, kind, key)
                DO UPDATE SET value=excluded.value, verified=1, expires_at=excluded.expires_at
                """,
                (clean_app, origin.strip().lower(), workspace.strip(), locale.strip().lower(), clean_kind, clean_key, clean_val, exp),
            )
        return True

    def query(
        self,
        *,
        app_class: str,
        origin: str = "",
        workspace: str = "",
        locale: str = "",
        now: float | None = None,
    ) -> list[AppMemoryFact]:
        t_now = time.time() if now is None else float(now)
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, app_class, origin, workspace, locale, kind, key, value, verified, expires_at
                FROM app_memory
                WHERE app_class = ? AND verified = 1 AND expires_at > ?
                  AND (origin = '' OR origin = ?)
                  AND (workspace = '' OR workspace = ?)
                  AND (locale = '' OR locale = ?)
                ORDER BY id ASC
                """,
                (app_class.strip().lower(), t_now, origin.strip().lower(), workspace.strip(), locale.strip().lower()),
            ).fetchall()
        return [
            AppMemoryFact(
                fact_id=int(r[0]),
                app_class=str(r[1]),
                origin=str(r[2]),
                workspace=str(r[3]),
                locale=str(r[4]),
                kind=str(r[5]),
                key=str(r[6]),
                value=str(r[7]),
                verified=bool(r[8]),
                expires_at=float(r[9]),
            )
            for r in rows
        ]

    def delete(self, *, app_class: str, key: str | None = None) -> int:
        with self._connect() as conn:
            if key is not None:
                cur = conn.execute(
                    "DELETE FROM app_memory WHERE app_class = ? AND key = ?",
                    (app_class.strip().lower(), str(key).strip()),
                )
            else:
                cur = conn.execute(
                    "DELETE FROM app_memory WHERE app_class = ?",
                    (app_class.strip().lower(),),
                )
            return int(cur.rowcount or 0)

    def prune_expired(self, *, now: float | None = None) -> int:
        t_now = time.time() if now is None else float(now)
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM app_memory WHERE expires_at <= ?", (t_now,))
            return int(cur.rowcount or 0)

    def search_bm25(
        self,
        query: str,
        *,
        app_class: str = "",
        origin: str = "",
        workspace: str = "",
        locale: str = "",
        limit: int = 8,
        now: float | None = None,
    ) -> list[AppMemoryFact]:
        """Rank verified non-expired UI hints using SQLite FTS5 BM25 (with safe LIKE fallback)."""
        t_now = time.time() if now is None else float(now)
        lim = max(1, min(100, int(limit)))
        clean_app = str(app_class or "").strip().lower()
        clean_origin = str(origin or "").strip().lower()
        clean_ws = str(workspace or "").strip()
        clean_loc = str(locale or "").strip().lower()

        fts_q = _build_fts_query(query)
        if not fts_q:
            if clean_app:
                return self.query(app_class=clean_app, origin=clean_origin, workspace=clean_ws, locale=clean_loc, now=t_now)[:lim]
            with self._connect() as conn:
                rows = conn.execute(
                    """
                    SELECT id, app_class, origin, workspace, locale, kind, key, value, verified, expires_at
                    FROM app_memory
                    WHERE verified = 1 AND expires_at > ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (t_now, lim),
                ).fetchall()
            return [self._row_to_fact(r) for r in rows]

        params: list[object] = [fts_q, t_now]
        where_extra = ""
        if clean_app:
            where_extra += " AND m.app_class = ?"
            params.append(clean_app)
        if clean_origin:
            where_extra += " AND (m.origin = '' OR m.origin = ?)"
            params.append(clean_origin)
        if clean_ws:
            where_extra += " AND (m.workspace = '' OR m.workspace = ?)"
            params.append(clean_ws)
        if clean_loc:
            where_extra += " AND (m.locale = '' OR m.locale = ?)"
            params.append(clean_loc)
        params.append(lim)

        rows = []
        if self._fts_enabled:
            try:
                with self._connect() as conn:
                    rows = conn.execute(
                        f"""
                        SELECT m.id, m.app_class, m.origin, m.workspace, m.locale, m.kind, m.key, m.value, m.verified, m.expires_at
                        FROM app_memory_fts f
                        JOIN app_memory m ON m.id = f.rowid
                        WHERE app_memory_fts MATCH ? AND m.verified = 1 AND m.expires_at > ?{where_extra}
                        ORDER BY bm25(app_memory_fts), m.id DESC
                        LIMIT ?
                        """,
                        params,
                    ).fetchall()
            except sqlite3.OperationalError:
                rows = []

        if not rows:
            # Fallback substring search when FTS5 is absent or query produced no stemmed hits.
            toks = [t for t in _FTS_TOKEN_RE.findall(str(query or "").lower())][:6]
            if not toks:
                return []
            like_clauses = " OR ".join(
                ["(lower(key) LIKE ? OR lower(value) LIKE ? OR lower(app_class) LIKE ?)"] * len(toks)
            )
            like_params: list[object] = [t_now]
            for t in toks:
                pat = f"%{t}%"
                like_params.extend([pat, pat, pat])
            fb_extra = ""
            if clean_app:
                fb_extra += " AND app_class = ?"
                like_params.append(clean_app)
            like_params.append(lim)
            with self._connect() as conn:
                rows = conn.execute(
                    f"""
                    SELECT id, app_class, origin, workspace, locale, kind, key, value, verified, expires_at
                    FROM app_memory
                    WHERE verified = 1 AND expires_at > ? AND ({like_clauses}){fb_extra}
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    like_params,
                ).fetchall()
        return [self._row_to_fact(r) for r in rows]

    @staticmethod
    def _row_to_fact(r: tuple) -> AppMemoryFact:
        return AppMemoryFact(
            fact_id=int(r[0]),
            app_class=str(r[1]),
            origin=str(r[2]),
            workspace=str(r[3]),
            locale=str(r[4]),
            kind=str(r[5]),
            key=str(r[6]),
            value=str(r[7]),
            verified=bool(r[8]),
            expires_at=float(r[9]),
        )

    def render_memory_block(
        self,
        *,
        app_class: str,
        origin: str = "",
        workspace: str = "",
        locale: str = "",
        query: str = "",
        max_tokens: int = 250,
    ) -> str:
        """Render optional `[App UI Memory]` hint block strictly bounded under `max_tokens` (~4 chars/token)."""
        if query.strip():
            facts = self.search_bm25(
                query,
                app_class=app_class,
                origin=origin,
                workspace=workspace,
                locale=locale,
                limit=16,
            )
            if not facts and app_class.strip():
                facts = self.query(app_class=app_class, origin=origin, workspace=workspace, locale=locale)
        else:
            facts = self.query(app_class=app_class, origin=origin, workspace=workspace, locale=locale)
        if not facts:
            return ""
        max_chars = max(64, int(max_tokens) * 4)
        lines = ["[App UI Memory] (hints only — revalidate against live screen):"]
        used = len(lines[0])
        for f in facts:
            line = f"- {f.kind}: {f.key} -> {f.value}"
            if used + len(line) + 1 > max_chars:
                break
            lines.append(line)
            used += len(line) + 1
        return "\n".join(lines) if len(lines) > 1 else ""

    def export_markdown(
        self,
        out_dir: str | Path,
        *,
        app_class: str = "",
        limit: int = 200,
    ) -> dict[str, str]:
        """Write readable redacted Markdown snapshots (`memory.md` and `scratchpad.md`).

        SQLite FTS5 stays authoritative; these files exist so users can inspect saved UI hints.
        """
        target = Path(out_dir).expanduser()
        target.mkdir(parents=True, exist_ok=True)
        now = time.time()
        with self._connect() as conn:
            if app_class.strip():
                rows = conn.execute(
                    """
                    SELECT id, app_class, origin, workspace, locale, kind, key, value, verified, expires_at
                    FROM app_memory
                    WHERE verified = 1 AND expires_at > ? AND app_class = ?
                    ORDER BY app_class, kind, key
                    LIMIT ?
                    """,
                    (now, app_class.strip().lower(), max(1, int(limit))),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, app_class, origin, workspace, locale, kind, key, value, verified, expires_at
                    FROM app_memory
                    WHERE verified = 1 AND expires_at > ?
                    ORDER BY app_class, kind, key
                    LIMIT ?
                    """,
                    (now, max(1, int(limit))),
                ).fetchall()

        facts = [self._row_to_fact(r) for r in rows]
        grouped: dict[str, list[AppMemoryFact]] = {}
        for f in facts:
            grouped.setdefault(f.app_class or "general", []).append(f)

        mem_lines = ["# Seatbox App UI Memory", ""]
        if not grouped:
            mem_lines.append("_No active verified facts._")
        for app_name, items in grouped.items():
            mem_lines.append(f"## {app_name}")
            mem_lines.append("")
            for f in items:
                val = redact_sensitive_text(f.value)
                scope = f" ({f.origin})" if f.origin else ""
                mem_lines.append(f"- **{f.kind}** `{f.key}`{scope}: {val}")
            mem_lines.append("")

        mem_path = target / "memory.md"
        atomic_write_text(mem_path, "\n".join(mem_lines).rstrip() + "\n", encoding="utf-8", mode=0o600)

        scratch_path = target / "scratchpad.md"
        if not scratch_path.exists():
            atomic_write_text(scratch_path, "# Seatbox Scratchpad\n\n_No entries yet._\n", encoding="utf-8", mode=0o600)

        return {"memory_md": str(mem_path), "scratchpad_md": str(scratch_path), "count": str(len(facts))}

