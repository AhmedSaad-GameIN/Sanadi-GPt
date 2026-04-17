import os
from dotenv import load_dotenv

load_dotenv()

OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")

CHAT_MODEL: str = os.getenv("CHAT_MODEL", "gpt-4o-mini")
EMBED_MODEL: str = os.getenv("EMBED_MODEL", "text-embedding-3-small")

CHROMA_PATH: str = os.getenv("CHROMA_PATH", "./chroma_db")
CHROMA_COLLECTION: str = os.getenv("CHROMA_COLLECTION", "sanadi_docs")
DOCUMENTS_DIR: str = os.getenv("DOCUMENTS_DIR", "./documents")
RAW_DATA_DIR: str = os.getenv("RAW_DATA_DIR", "./raw_data")

TOP_K: int = int(os.getenv("TOP_K", "5"))
CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "50"))

if not OPENAI_API_KEY:
    raise EnvironmentError("OPENAI_API_KEY is not set. Copy .env.example to .env and fill it in.")
