from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

DATABASE_URL = "sqlite:///karen.db"

engine = create_engine(DATABASE_URL, echo=False)
SessionLocal = sessionmaker(autocommit=False, autoflash=False, bind=engine)

# Base class for all models
Base = declarative_base()

def get_db():
    """Dependency-style function for database sessions."""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()