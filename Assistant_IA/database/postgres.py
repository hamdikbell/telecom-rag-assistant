from os import getenv
from dotenv import load_dotenv

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

 
load_dotenv()
Password = getenv("passworddatabase")
if Password is None:
    raise ValueError("La variable 'passworddatabase' n'a pas été trouvée. Vérifie ton fichier .env et son emplacement.")

DATABASE_URL = (
    "postgresql://postgres:" + Password + "@localhost:5432/Assistant_ia"
)



engine = create_engine(
    DATABASE_URL,
    echo=False
)


SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)


Base = declarative_base()


def get_db():
    db = SessionLocal()
    try:
        return db
    finally:
        db.close()