"""Back up, verify and restore the product's data (app/backup.py).

    python scripts/backup.py create  [--out backups] [--label before-upgrade]
    python scripts/backup.py verify  backups/backup-20261205T120000Z
    python scripts/backup.py restore backups/backup-20261205T120000Z [--force]

Paths come from the server settings (DATABASE_URL, KB_STORE_DIR, UPLOAD_DIR,
environment or .env). Stop the server before a restore.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import backup  # noqa: E402
from app.config import get_settings  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    create = sub.add_parser("create", help="write a new backup folder")
    create.add_argument("--out", default="backups", help="folder that receives the backup (default: backups)")
    create.add_argument("--label", default=None, help="added to the folder name")
    check = sub.add_parser("verify", help="check a backup against its manifest")
    check.add_argument("backup")
    restore = sub.add_parser("restore", help="replace the data with a backup (stop the server first)")
    restore.add_argument("backup")
    restore.add_argument("--force", action="store_true", help="replace existing data")
    args = parser.parse_args(argv)

    settings = get_settings()
    try:
        if args.command == "create":
            path = backup.create(
                settings.database_url, settings.kb_store_dir, settings.upload_dir, args.out, args.label
            )
            manifest = backup.verify(str(path))
            print(f"backup written: {path}")
            print(json.dumps({"schema_version": manifest["schema_version"], "counts": manifest["counts"]}))
        elif args.command == "verify":
            manifest = backup.verify(args.backup)
            print(f"ok: {len(manifest['files'])} files, schema {manifest['schema_version']}, {manifest['counts']}")
        else:
            out = backup.restore(
                args.backup, settings.database_url, settings.kb_store_dir, settings.upload_dir, args.force
            )
            print(json.dumps(out))
    except backup.BackupError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
