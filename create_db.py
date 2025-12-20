from modules.database import Base, engine
from modules import models

print("🔧 Creating SQLite database...")
Base.metadata.create_all(bind=engine)
print("✅ Database setup complete: karen.db created.")