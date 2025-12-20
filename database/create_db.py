from database.database import Base, engine
from database import models

print("🔧 Creating SQLite database...")
Base.metadata.create_all(bind=engine)
print("✅ Database setup complete: karen.db created.")