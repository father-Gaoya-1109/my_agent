"""
Document models and data structures
"""
from datetime import datetime
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from enum import Enum

class DocumentStatus(str, Enum):
    UPLOADED = "uploaded"
    PROCESSING = "processing"
    PROCESSED = "processed"
    FAILED = "failed"

class DocumentType(str, Enum):
    PDF = "pdf"
    DOCX = "docx"
    CSV = "csv"
    TXT = "txt"
    XLSX = "xlsx"

class DocumentChunk(BaseModel):
    """Represents a chunk of text from a document"""
    id: str
    document_id: str
    content: str
    chunk_index: int
    start_char: int
    end_char: int
    metadata: Dict[str, Any] = Field(default_factory=dict)
    embedding: Optional[List[float]] = None
    
class Document(BaseModel):
    """Represents a document in the system"""
    id: str
    filename: str
    original_filename: str
    file_path: str
    file_size: int
    document_type: DocumentType
    status: DocumentStatus
    upload_time: datetime
    processed_time: Optional[datetime] = None
    chunk_count: int = 0
    metadata: Dict[str, Any] = Field(default_factory=dict)
    
class SearchResult(BaseModel):
    """Represents a search result"""
    chunk_id: str
    document_id: str
    document_name: str
    content: str
    score: float
    metadata: Dict[str, Any] = Field(default_factory=dict)
    
class QAResult(BaseModel):
    """Represents a question-answering result"""
    question: str
    answer: str
    sources: List[SearchResult]
    confidence: float
    processing_time: float
    retrieval_rounds: int = 3