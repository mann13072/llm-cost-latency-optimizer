"""Scoped exact-response cache with TTL freshness enforcement."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ExactCacheKey:
    """Scoped exact-response cache key.

    Includes authorized tenant scope, effective input hash, provider, model,
    parameters, prompt/tool versions, and optional source data version.
    """

    tenant_scope: str
    effective_input_hash: str
    provider: str
    model: str
    parameters: dict[str, Any]
    prompt_version: str
    tool_version: str
    max_output_tokens: int = 512
    source_data_version: str | None = None

    def digest(self) -> str:
        canonical = json.dumps(
            {
                "tenant_scope": self.tenant_scope,
                "effective_input_hash": self.effective_input_hash,
                "provider": self.provider,
                "model": self.model,
                "parameters": self.parameters,
                "prompt_version": self.prompt_version,
                "tool_version": self.tool_version,
                "max_output_tokens": self.max_output_tokens,
                "source_data_version": self.source_data_version,
            },
            sort_keys=True,
            ensure_ascii=True,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CachedResponse:
    output_text: str
    tool_calls: tuple[dict[str, Any], ...]
    cached_at: float
    expires_at: float


class ExactResponseCache:
    """SQLite-backed exact-response cache for features approved for reuse."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS exact_cache (
                    cache_key TEXT PRIMARY KEY,
                    output_text TEXT NOT NULL,
                    tool_calls_json TEXT NOT NULL,
                    cached_at REAL NOT NULL,
                    expires_at REAL NOT NULL
                )
                """
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def get(self, key: ExactCacheKey, *, now: float | None = None) -> CachedResponse | None:
        now_ts = time.time() if now is None else now
        digest = key.digest()
        with self._lock:
            row = self._conn.execute(
                "SELECT output_text, tool_calls_json, cached_at, expires_at FROM exact_cache WHERE cache_key = ?",
                (digest,),
            ).fetchone()
            if row is None:
                return None
            if float(row["expires_at"]) <= now_ts:
                self._conn.execute("DELETE FROM exact_cache WHERE cache_key = ?", (digest,))
                self._conn.commit()
                return None
            return CachedResponse(
                output_text=row["output_text"],
                tool_calls=tuple(json.loads(row["tool_calls_json"])),
                cached_at=float(row["cached_at"]),
                expires_at=float(row["expires_at"]),
            )

    def put(
        self,
        key: ExactCacheKey,
        output_text: str,
        *,
        tool_calls: tuple[dict[str, Any], ...] = (),
        ttl_seconds: int = 3600,
        now: float | None = None,
    ) -> None:
        now_ts = time.time() if now is None else now
        expires_at = now_ts + max(1, ttl_seconds)
        digest = key.digest()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO exact_cache (
                    cache_key, output_text, tool_calls_json, cached_at, expires_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (digest, output_text, json.dumps(list(tool_calls)), now_ts, expires_at),
            )
            self._conn.commit()
