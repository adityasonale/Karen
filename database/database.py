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
    """Create all tables if they don't exist yet."""
    from database import models  # noqa: F401 — import so models register with Base
    Base.metadata.create_all(bind=engine)


def get_db():
    """Dependency-style function for database sessions."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()