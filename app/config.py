"""
Central configuration. All tunables are environment-overridable (see .env.example)
so the same code runs identically in local dev and in Docker.
"""
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- storage paths (everything stays on local disk) ---------------------
    storage_dir: Path = ROOT / "storage"
    chroma_dir: Path = ROOT / "storage" / "chroma"
    sqlite_path: Path = ROOT / "storage" / "documents.db"
    upload_dir: Path = ROOT / "storage" / "uploads"

    # --- OCR ----------------------------------------------------------------
    tesseract_cmd: str = "tesseract"        # path to the binary if not on PATH
    tesseract_langs: str = "ben+eng"        # Bangla + English
    ocr_dpi: int = 300                      # render resolution for scanned PDFs
    pdf_text_min_chars: int = 40            # below this -> treat page as scanned

    # --- chunking -----------------------------------------------------------
    chunk_size: int = 700                   # target characters per chunk
    chunk_overlap: int = 120                # character overlap between chunks

    # --- embeddings ---------------------------------------------------------
    # 'auto' -> use sentence-transformers if installed + model available,
    #           otherwise fall back to the offline hashing embedder.
    embed_backend: str = "auto"             # auto | st | hash
    embed_model: str = "BAAI/bge-m3"        # strong multilingual (Bangla+English)

    # --- vector store -------------------------------------------------------
    collection_name: str = "doc_chunks"

    # --- generation (local LLM) --------------------------------------------
    llm_backend: str = "auto"               # auto | ollama | extractive
    ollama_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"          # 'aya' or 'qwen2.5' are stronger for Bangla
    top_k: int = 5                          # chunks retrieved per query

    def ensure_dirs(self):
        for d in (self.storage_dir, self.chroma_dir, self.upload_dir):
            Path(d).mkdir(parents=True, exist_ok=True)


settings = Settings()
settings.ensure_dirs()
