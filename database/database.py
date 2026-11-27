import os

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

os.makedirs("data", exist_ok=True)  # sqlite can't create the file in a missing dir
DATABASE_URL = "sqlite:///data/karen.db"

engine = create_engine(DATABASE_URL, echo=False)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Base class for all models
Base = declarative_base()


def init_db():
    """Bring data/karen.db up to the latest migration (database/migrate.py)."""
    from database import models  # noqa: F401 — import so models register with Base
    from database.migrate import upgrade
    upgrade(engine, Base.metadata)


def get_db():
    """Dependency-style function for database sessions."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()