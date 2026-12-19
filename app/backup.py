"""Backup and restore of everything the product stores (Stage 13).

A backup is one folder:

    backup-<UTC time>/
        manifest.json        what was copied: SHA-256 of every file, the schema version and the source paths
        metadata.sqlite3     the metadata database (users, workspaces, KBs, documents, chunks, graph,
                             conversations, feedback, traces, audit), copied with SQLite's online backup API
        kb_chroma/           per-knowledge-base vector collections (KB_STORE_DIR)
        uploads/             the uploaded files (UPLOAD_DIR)

The database copy is consistent even while the server runs. The vector store and
the uploads are copied file by file, so take the backup while no document is being
processed. Stopping the server makes that certain.

Restore checks every file against the manifest first and refuses a damaged backup.
It refuses to overwrite existing data unless `force` is set. It rewrites the stored
upload paths when the upload folder has moved, so documents can still be read again
after a restore to another machine. The backup may come from an older schema:
opening the database afterwards applies the pending migrations.

Command line: `python scripts/backup.py create|verify|restore` (see `--help`).
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import sqlite3
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.storage.db import sqlite_path

FORMAT = "hrr-backup-1"
DB_FILE = "metadata.sqlite3"
PARTS = {"kb_chroma": "kb_store_dir", "uploads": "upload_dir"}
log = logging.getLogger("app.backup")


class BackupError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _files(root: Path) -> Dict[str, str]:
    return {
        p.relative_to(root).as_posix(): _sha256(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p.name != "manifest.json"
    }


def create(database_url: str, kb_store_dir: str, upload_dir: str, out_dir: str, label: Optional[str] = None) -> Path:
    """Write a backup folder under `out_dir` and return its path."""
    source_db = sqlite_path(database_url)
    if source_db == ":memory:" or not Path(source_db).is_file():
        raise BackupError(f"no database file at {source_db}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target = Path(out_dir) / f"backup-{stamp}{'-' + label if label else ''}"
    if target.exists():
        raise BackupError(f"{target} already exists")
    target.mkdir(parents=True)
    try:
        src = sqlite3.connect(source_db)
        dst = sqlite3.connect(target / DB_FILE)
        with dst:
            src.backup(dst)
        version = dst.execute("SELECT COALESCE(MAX(version), 0) FROM schema_version").fetchone()[0]
        counts = {
            table: dst.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("knowledge_bases", "documents", "chunks", "users", "conversations")
            if dst.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)).fetchone()
        }
        src.close()
        dst.close()
        sources = {"kb_store_dir": kb_store_dir, "upload_dir": upload_dir}
        for part, setting in PARTS.items():
            folder = Path(sources[setting])
            if folder.is_dir():
                shutil.copytree(folder, target / part, ignore=shutil.ignore_patterns("*.part"))
            else:
                (target / part).mkdir()
        manifest = {
            "format": FORMAT,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "schema_version": version,
            "counts": counts,
            "sources": {"database": source_db, **{k: str(Path(v).resolve()) for k, v in sources.items()}},
            "files": _files(target),
        }
        (target / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    except BaseException:
        shutil.rmtree(target, ignore_errors=True)
        raise
    return target


def verify(backup_dir: str) -> Dict[str, Any]:
    """The manifest, after checking every file is present and unchanged."""
    root = Path(backup_dir)
    path = root / "manifest.json"
    if not path.is_file():
        raise BackupError(f"{root} has no manifest.json; not a backup")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("format") != FORMAT:
        raise BackupError(f"unknown backup format {manifest.get('format')!r}")
    actual = _files(root)
    expected = manifest["files"]
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    changed = sorted(name for name in set(expected) & set(actual) if expected[name] != actual[name])
    if missing or extra or changed:
        raise BackupError(f"backup damaged: missing {missing[:5]}, unexpected {extra[:5]}, changed {changed[:5]}")
    return manifest


def _has_data(database_url: str, kb_store_dir: str, upload_dir: str) -> bool:
    db = sqlite_path(database_url)
    if Path(db).is_file() and Path(db).stat().st_size > 0:
        return True
    return any(Path(d).is_dir() and any(Path(d).iterdir()) for d in (kb_store_dir, upload_dir))


def restore(backup_dir: str, database_url: str, kb_store_dir: str, upload_dir: str, force: bool = False) -> Dict:
    """Put a verified backup in place. Existing data is replaced only with `force`."""
    manifest = verify(backup_dir)
    if _has_data(database_url, kb_store_dir, upload_dir) and not force:
        raise BackupError("the target already has data; stop the server and pass force to replace it")
    root = Path(backup_dir)
    db_target = Path(sqlite_path(database_url))
    db_target.parent.mkdir(parents=True, exist_ok=True)
    for suffix in ("", "-wal", "-shm", "-journal"):
        Path(str(db_target) + suffix).unlink(missing_ok=True)
    src = sqlite3.connect(root / DB_FILE)
    dst = sqlite3.connect(db_target)
    with dst:
        src.backup(dst)
    src.close()
    targets = {"kb_store_dir": kb_store_dir, "upload_dir": upload_dir}
    for part, setting in PARTS.items():
        folder = Path(targets[setting])
        if folder.exists():
            shutil.rmtree(folder)
        shutil.copytree(root / part, folder)
    # the uploads may live somewhere else now: point the documents at the new folder
    old_uploads = manifest["sources"]["upload_dir"]
    new_uploads = str(Path(upload_dir).resolve())
    moved = 0
    if old_uploads != new_uploads:
        with dst:
            rows = dst.execute("SELECT id, stored_path FROM documents WHERE stored_path != ''").fetchall()
            for doc_id, stored in rows:
                stored_path = Path(stored)
                try:
                    relative = stored_path.relative_to(old_uploads)
                except ValueError:
                    continue
                dst.execute(
                    "UPDATE documents SET stored_path = ? WHERE id = ?", (str(Path(new_uploads) / relative), doc_id)
                )
                moved += 1
    dst.close()
    return {"restored_from": str(root), "schema_version": manifest["schema_version"], "paths_rewritten": moved}


# ------------------------------------------------------------ online backups (Stage 16)


def list_backups(out_dir: str) -> List[Dict[str, Any]]:
    """Backups under `out_dir`, newest first, with what their manifests say (files are not re-hashed)."""
    rows = []
    for manifest_path in Path(out_dir).glob("backup-*/manifest.json") if Path(out_dir).is_dir() else []:
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        rows.append(
            {
                "name": manifest_path.parent.name,
                "created_at": manifest.get("created_at"),
                "schema_version": manifest.get("schema_version"),
                "counts": manifest.get("counts", {}),
                "files": len(manifest.get("files", {})),
            }
        )
    return sorted(rows, key=lambda r: r["created_at"] or "", reverse=True)


def prune(out_dir: str, keep: int) -> List[str]:
    """Delete all but the newest `keep` backups (0 keeps all). Returns the names removed."""
    if keep <= 0:
        return []
    removed = []
    for row in list_backups(out_dir)[keep:]:
        shutil.rmtree(Path(out_dir) / row["name"], ignore_errors=True)
        removed.append(row["name"])
    return removed


def take(svc: Any, settings: Any, label: Optional[str] = None) -> Dict[str, Any]:
    """A consistent backup while the server runs: no document is processed or deleted while it is taken
    (the ingestion service's write lock), then the oldest beyond BACKUP_KEEP are pruned."""
    started = time.perf_counter()
    with svc.write_lock:
        path = create(settings.database_url, settings.kb_store_dir, settings.upload_dir, settings.backup_dir, label)
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    pruned = prune(settings.backup_dir, settings.backup_keep)
    return {
        "name": path.name,
        "schema_version": manifest["schema_version"],
        "counts": manifest["counts"],
        "files": len(manifest["files"]),
        "seconds": round(time.perf_counter() - started, 2),
        "pruned": pruned,
    }


class Scheduler:
    """Takes a backup every BACKUP_INTERVAL_HOURS in a background thread (started with the server)."""

    def __init__(self, svc: Any, settings: Any):
        self.svc, self.settings = svc, settings
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.last: Optional[Dict[str, Any]] = None

    def start(self) -> None:
        if self.settings.backup_interval_hours <= 0 or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._loop, name="backup-scheduler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(5)
        self._thread = None

    def _loop(self) -> None:
        interval = self.settings.backup_interval_hours * 3600
        while not self._stop.wait(interval):
            try:
                self.last = take(self.svc, self.settings, label="scheduled")
                log.info("scheduled backup written", extra={"backup": self.last["name"], "pruned": self.last["pruned"]})
            except Exception:  # noqa: BLE001 - a failed backup is logged (and visible in metrics), never fatal
                log.exception("scheduled backup failed")
