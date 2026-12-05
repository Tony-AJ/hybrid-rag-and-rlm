"""Apply the retention settings now (app/retention.py).

    python scripts/purge.py            # remove what is past RETENTION_DAYS / AUDIT_RETENTION_DAYS
    python scripts/purge.py --dry-run  # only count it

The server also purges at start and on POST /v1/admin/retention/purge.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.retention import purge  # noqa: E402
from app.storage.db import Database  # noqa: E402
from app.storage.repos import Repos  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="count, do not delete")
    args = parser.parse_args(argv)
    settings = get_settings()
    repos = Repos(Database(settings.database_url))
    out = purge(repos, settings.retention_days, settings.audit_retention_days, dry_run=args.dry_run)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
