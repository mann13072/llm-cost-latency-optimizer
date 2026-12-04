"""Consistent SQLite online backup, verified restore, and strict retention pruning."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import shutil
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Required backup order: support_app.db first, then traces.db, then registry.db
DB_FILENAMES: tuple[str, ...] = ("support_app.db", "traces.db", "registry.db")
BACKUP_DIR_RE = re.compile(r"^backup_\d{8}T\d{6}Z$")
MANIFEST_FILENAME = "backup_manifest.json"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65_536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _check_sqlite_integrity(db_path: Path) -> None:
    conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=10.0)
    try:
        rows = conn.execute("PRAGMA integrity_check").fetchall()
    finally:
        conn.close()
    if len(rows) != 1 or rows[0][0] != "ok":
        raise RuntimeError(f"SQLite integrity_check failed for {db_path.name}: {rows}")


def create_backup(data_dir: str | Path, out_dir: str | Path) -> Path:
    """Create a consistent online backup of support_app.db, traces.db, and registry.db.

    Uses sqlite3.Connection.backup (WAL-safe), validates PRAGMA integrity_check on each
    copy, and writes backup_manifest.json. Cleans up partial backup folders on failure.
    """
    src_dir = Path(data_dir)
    dest_root = Path(out_dir)
    dest_root.mkdir(parents=True, exist_ok=True)

    # Pick a unique UTC backup_YYYYMMDDTHHMMSSZ directory name
    backup_dir: Path | None = None
    created_utc = ""
    for _ in range(3):
        now = datetime.now(timezone.utc)
        stamp = now.strftime("%Y%m%dT%H%M%SZ")
        candidate = dest_root / f"backup_{stamp}"
        if not candidate.exists():
            backup_dir = candidate
            created_utc = now.strftime("%Y-%m-%dT%H:%M:%SZ")
            break
        time.sleep(1.05)
    if backup_dir is None:
        raise FileExistsError(f"Backup directory collision in {dest_root}")

    backup_dir.mkdir(parents=False, exist_ok=False)
    try:
        manifest_files: list[dict[str, Any]] = []
        for db_name in DB_FILENAMES:
            src_path = src_dir / db_name
            if not src_path.is_file():
                raise FileNotFoundError(f"Required source database not found: {src_path}")
            dst_path = backup_dir / db_name

            src_conn = sqlite3.connect(
                f"{src_path.resolve().as_uri()}?mode=ro",
                uri=True,
                timeout=10.0,
            )
            dst_conn = sqlite3.connect(str(dst_path), timeout=10.0)
            try:
                src_conn.backup(dst_conn, pages=64, sleep=0.005)
            finally:
                dst_conn.close()
                src_conn.close()

            _check_sqlite_integrity(dst_path)
            manifest_files.append(
                {
                    "name": db_name,
                    "size_bytes": dst_path.stat().st_size,
                    "sha256": _sha256_file(dst_path),
                }
            )

        manifest = {
            "created_at_utc": created_utc,
            "files": manifest_files,
        }
        (backup_dir / MANIFEST_FILENAME).write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8",
        )
        return backup_dir
    except Exception:
        shutil.rmtree(backup_dir, ignore_errors=True)
        raise


def restore_backup(backup_dir: str | Path, data_dir: str | Path) -> None:
    """Verify manifest hashes and integrity_check, then restore into an empty data_dir."""
    bdir = Path(backup_dir)
    ddir = Path(data_dir)

    if ddir.exists():
        existing_dbs = [p.name for p in ddir.iterdir() if p.is_file() and p.suffix == ".db"]
        if existing_dbs:
            raise FileExistsError(
                f"Refusing to restore into '{ddir}': directory already contains database files ({existing_dbs})."
            )

    manifest_path = bdir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Backup manifest missing: {manifest_path}")

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files_by_name = {entry["name"]: entry for entry in manifest.get("files", [])}

    for db_name in DB_FILENAMES:
        entry = files_by_name.get(db_name)
        if entry is None:
            raise ValueError(f"Backup manifest missing required database entry: {db_name}")
        src_path = bdir / db_name
        if not src_path.is_file():
            raise FileNotFoundError(f"Backup file missing: {src_path}")

        actual_size = src_path.stat().st_size
        if int(entry["size_bytes"]) != actual_size:
            raise ValueError(
                f"Size mismatch for {db_name}: manifest={entry['size_bytes']} actual={actual_size}"
            )
        actual_hash = _sha256_file(src_path)
        if not hmac.compare_digest(str(entry["sha256"]).lower(), actual_hash.lower()):
            raise ValueError(f"SHA-256 checksum mismatch for {db_name}")

        _check_sqlite_integrity(src_path)

    ddir.mkdir(parents=True, exist_ok=True)
    for db_name in DB_FILENAMES:
        shutil.copy2(bdir / db_name, ddir / db_name)


def prune_backups(out_dir: str | Path, keep: int = 14) -> list[Path]:
    """Delete oldest backup_YYYYMMDDTHHMMSSZ directories in out_dir, keeping the newest `keep`."""
    if keep < 0:
        raise ValueError("keep must be >= 0")
    root = Path(out_dir).resolve()
    if not root.is_dir():
        return []

    matching: list[Path] = []
    for entry in root.iterdir():
        if entry.is_symlink() or not entry.is_dir():
            continue
        if not BACKUP_DIR_RE.fullmatch(entry.name):
            continue
        if entry.resolve().parent != root:
            continue
        matching.append(entry)

    matching.sort(key=lambda p: p.name)
    to_delete = matching if keep == 0 else matching[:-keep]
    deleted: list[Path] = []
    for folder in to_delete:
        shutil.rmtree(folder)
        deleted.append(folder)
    return deleted
