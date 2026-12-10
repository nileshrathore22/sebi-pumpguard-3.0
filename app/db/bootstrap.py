"""Database snapshot bootstrap helper for zero-config cloud/local deployments."""

from __future__ import annotations

import gzip
import shutil
import sqlite3
from pathlib import Path

from app.core.config import settings
from app.core.logging import logger

SNAPSHOT_PATH = Path("data/snapshot/pumpguard_snapshot.db.gz")


def ensure_database_ready() -> None:
    """Decompresses the pre-populated SQLite snapshot if the configured SQLite DB is missing or empty."""
    db_url = settings.DATABASE_URL
    if not db_url.startswith("sqlite:///"):
        return

    raw_path = db_url.replace("sqlite:///", "", 1)
    if raw_path == ":memory:" or not raw_path:
        return

    target = Path(raw_path)
    needs_seed = not target.exists() or target.stat().st_size < 16_384

    if not needs_seed:
        try:
            conn = sqlite3.connect(target)
            row = conn.execute("SELECT count(*) FROM stocks").fetchone()
            conn.close()
            if not row or row[0] == 0:
                needs_seed = True
        except Exception:
            needs_seed = True

    if needs_seed and SNAPSHOT_PATH.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_target = target.with_suffix(".db.tmp")
        with gzip.open(SNAPSHOT_PATH, "rb") as f_in, open(tmp_target, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        shutil.move(str(tmp_target), str(target))
        logger.info(f"Restored pre-populated SQLite snapshot to {target}")
