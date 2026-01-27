from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime

# Création du fichier de base de données local (sqlite)
SQLALCHEMY_DATABASE_URL = "sqlite:///./truthlens.db"

# Configuration du moteur
engine = create_engine(
    SQLALCHEMY_DATABASE_URL, connect_args={"check_same_thread": False}
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

Base = declarative_base()

# --- DÉFINITION DE LA TABLE 
class ScanRecord(Base):
    __tablename__ = "scans"

    id = Column(Integer, primary_key=True, index=True)
    filename = Column(String, index=True)
    upload_type = Column(String) # "file" ou "url"
    fake_probability = Column(Float)
    is_fake = Column(Boolean)
    confidence = Column(String)
    timestamp = Column(DateTime, default=datetime.utcnow)

# Créer les tables 
Base.metadata.create_all(bind=engine)

# Fonction utilitaire pour récupérer la DB dans les endpoints
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()