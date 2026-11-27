"""
Alembic environment. Karen runs migrations through database/migrate.py, which
hands over its connection in config.attributes. The alembic CLI (run from the
project root, see alembic.ini) gets none and connects to data/karen.db itself.
"""
from logging.config import fileConfig

from alembic import context

from database.database import Base, engine
from database import models  # noqa: F401 — registers the tables on Base.metadata

config = context.config
if config.config_file_name:   # CLI only: Karen's own logging is already set up
    fileConfig(config.config_file_name)


def _run(connection) -> None:
    # Batch mode: SQLite can't ALTER most things, so changes rebuild the table.
    context.configure(connection=connection, target_metadata=Base.metadata, render_as_batch=True)
    with context.begin_transaction():
        context.run_migrations()


connection = config.attributes.get("connection")
if connection is not None:
    _run(connection)
else:
    with engine.begin() as connection:
        _run(connection)
