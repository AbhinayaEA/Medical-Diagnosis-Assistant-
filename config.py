from pathlib import Path


# -----------------------------------------
# PROJECT PATH
# -----------------------------------------

BASE_DIR = Path(__file__).resolve().parent


# -----------------------------------------
# DATA DIRECTORIES
# -----------------------------------------

RAW_DATA_DIR = BASE_DIR / "data" / "raw"

PROCESSED_DATA_DIR = BASE_DIR / "data" / "processed"

KNOWLEDGE_BASE_DIR = BASE_DIR / "data" / "knowledge_base"

MODELS_DIR = BASE_DIR / "models"


# -----------------------------------------
# FAISS FILES
# -----------------------------------------

FAISS_INDEX_PATH = KNOWLEDGE_BASE_DIR / "medical.faiss"

DOCUMENTS_PATH = KNOWLEDGE_BASE_DIR / "documents.json"


# -----------------------------------------
# EMBEDDING MODEL
# -----------------------------------------

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


# -----------------------------------------
# OLLAMA / LLM
# -----------------------------------------

OLLAMA_URL = "http://localhost:11434"

LLM_MODEL = "llama3.2:3b"


# -----------------------------------------
# RAG SETTINGS
# -----------------------------------------

TOP_K = 5

CHUNK_SIZE = 700

CHUNK_OVERLAP = 100