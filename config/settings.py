"""
Configuration settings for the RAG Document QA Platform
"""
import os
from pathlib import Path
from pydantic_settings import BaseSettings
from typing import List, Optional

class Settings(BaseSettings):
    # Application settings
    APP_NAME: str = "RAG Document QA Platform"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True
    
    # Server settings
    HOST: str = "0.0.0.0"
    PORT: int = 12000
    GRADIO_PORT: int = 12001
    
    # File paths
    BASE_DIR: Path = Path(__file__).parent.parent
    DATA_DIR: Path = BASE_DIR / "data"
    DOCUMENTS_DIR: Path = DATA_DIR / "documents"
    EMBEDDINGS_DIR: Path = DATA_DIR / "embeddings"
    INDEXES_DIR: Path = DATA_DIR / "indexes"
    
    # Document processing
    MAX_FILE_SIZE: int = 50 * 1024 * 1024  # 50MB
    SUPPORTED_FORMATS: List[str] = [".pdf", ".docx", ".csv", ".txt", ".xlsx"]
    CHUNK_SIZE: int = 512
    CHUNK_OVERLAP: int = 50
    
    # Embedding settings
    EMBEDDING_MODEL: str = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DIMENSION: int = 384
    
    # Retrieval settings
    TOP_K_RETRIEVAL: int = 20
    TOP_K_RERANK: int = 5
    BM25_WEIGHT: float = 0.3
    VECTOR_WEIGHT: float = 0.7
    
    # LLM settings
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    DEFAULT_MODEL: str = "llama2"
    MAX_TOKENS: int = 2048
    TEMPERATURE: float = 0.1
    
    # Three-round retrieval settings
    ROUND1_TOP_K: int = 50
    ROUND2_TOP_K: int = 20
    ROUND3_TOP_K: int = 10
    
    # Cross encoder settings
    CROSS_ENCODER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    
    # Database settings
    DATABASE_URL: str = "sqlite:///./data/documents.db"
    
    class Config:
        env_file = ".env"
        case_sensitive = True

# Create global settings instance
settings = Settings()

# Ensure directories exist
for directory in [settings.DATA_DIR, settings.DOCUMENTS_DIR, 
                 settings.EMBEDDINGS_DIR, settings.INDEXES_DIR]:
    directory.mkdir(parents=True, exist_ok=True)