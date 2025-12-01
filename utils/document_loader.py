# utils/document_loader.py
from pathlib import Path
from config.config import CHROMA_DIR, CHROMA_COLLECTION

# Helper to return the persisted chroma path
def chroma_persist_path():
    return str(CHROMA_DIR)
