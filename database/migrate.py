"""
Schema migrations for data/karen.db (Alembic, scripts in database/migrations/).

init_db() calls upgrade() on every start (Karen, the Celery tasks, scripts.py),
so a new migration is applied by whichever process starts first. A file lock
keeps two processes from migrating at once, and the database is backed up
before any migration runs.

A database made before migrations (by create_all) has no alembic_version
table. It is adopted: checked against the models and stamped at the baseline.
Tables, columns or indexes it has that the models don't are left alone
(logged). Anything the models have that it lacks stops startup instead of
being guessed at.

To change the schema: edit database/models.py, then from the project root
    alembic revision --autogenerate -m "what changed"
read the generated file in database/migrations/versions/, fix what
autogenerate got wrong, and commit it with the model change.
"""
import sqlite3
from datetime import datetime
from pathlib import Path

from alembic import command
from alembic.autogenerate import compare_metadata
from alembic.config import Config
from alembic.runtime.migration import MigrationContext
from alembic.script import ScriptDirectory
from filelock import FileLock
from sqlalchemy import inspect

from utils.logger import get_logger

logger = get_logger(__name__)

MIGRATIONS_DIR = Path(__file__).parent / "migrations"
BASELINE = "0001"
# Differences where the database has more than the models: harmless, left as they are.
_TOLERATED = {"remove_table", "remove_column", "remove_index"}


def upgrade(engine, metadata) -> None:
    """Bring the database up to the latest migration, adopting a pre-migration database first."""
    db_path = Path(engine.url.database)
    with FileLock(str(db_path) + ".lock"):
        with engine.begin() as conn:
            cfg = _config(conn)
            tables = set(inspect(conn).get_table_names())
            legacy = bool(tables) and "alembic_version" not in tables
            current = MigrationContext.configure(conn).get_current_revision()
            head = ScriptDirectory.from_config(cfg).get_current_head()
            if not legacy and current == head:
                return
            if tables:
                _backup(db_path)
            if legacy:
                _adopt(conn, metadata, cfg)
            command.upgrade(cfg, "head")
            logger.info("Database migrated to %s", head)


def _config(connection) -> Config:
    cfg = Config()
    cfg.set_main_option("script_location", str(MIGRATIONS_DIR))
    cfg.attributes["connection"] = connection   # env.py migrates on this connection
    return cfg


def _backup(db_path: Path) -> None:
    """Copy the database next to itself (SQLite's online backup, safe while it's open)."""
    target = db_path.with_name(f"{db_path.name}.bak-{datetime.now():%Y%m%d-%H%M%S}")
    src, dst = sqlite3.connect(db_path), sqlite3.connect(target)
    try:
        src.backup(dst)
    finally:
        src.close()
        dst.close()
    logger.info("Backed up %s to %s before migrating", db_path, target)


def _adopt(conn, metadata, cfg: Config) -> None:
    """Stamp a database made by create_all at the baseline, after checking it matches the models."""
    metadata.create_all(conn)   # what init_db did before migrations: add tables this database lacks
    diffs = compare_metadata(MigrationContext.configure(conn), metadata)
    blocking = [d for d in diffs if _kind(d) not in _TOLERATED]
    if blocking:
        raise RuntimeError(
            "data/karen.db doesn't match database/models.py, so it can't be stamped at the "
            f"migration baseline. Differences: {blocking}"
        )
    for d in diffs:
        logger.warning("In the database but not the models, left as is: %s", d)
    command.stamp(cfg, BASELINE)
    logger.info("Adopted the existing database at migration baseline %s", BASELINE)


def _kind(diff) -> str:
    # compare_metadata gives a tuple per change, or a list of tuples for modify_* changes.
    return diff[0] if isinstance(diff, tuple) else diff[0][0]
