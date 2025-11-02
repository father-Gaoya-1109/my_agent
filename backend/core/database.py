"""
Database management for document storage
"""
import sqlite3
import json
from datetime import datetime
from typing import List, Optional, Dict, Any
from pathlib import Path
from loguru import logger

from backend.models import Document, DocumentChunk, DocumentStatus, DocumentType
from config import settings

class DatabaseManager:
    """Manages SQLite database for document metadata"""
    
    def __init__(self):
        self.db_path = settings.DATA_DIR / "documents.db"
        self.init_database()
    
    def init_database(self):
        """Initialize database tables"""
        try:
            # Ensure data directory exists
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                # Documents table
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS documents (
                        id TEXT PRIMARY KEY,
                        filename TEXT NOT NULL,
                        original_filename TEXT NOT NULL,
                        file_path TEXT NOT NULL,
                        file_size INTEGER NOT NULL,
                        document_type TEXT NOT NULL,
                        status TEXT NOT NULL,
                        upload_time TEXT NOT NULL,
                        processed_time TEXT,
                        chunk_count INTEGER DEFAULT 0,
                        metadata TEXT DEFAULT '{}'
                    )
                """)
                
                # Document chunks table
                cursor.execute("""
                    CREATE TABLE IF NOT EXISTS document_chunks (
                        id TEXT PRIMARY KEY,
                        document_id TEXT NOT NULL,
                        content TEXT NOT NULL,
                        chunk_index INTEGER NOT NULL,
                        start_char INTEGER NOT NULL,
                        end_char INTEGER NOT NULL,
                        metadata TEXT DEFAULT '{}',
                        FOREIGN KEY (document_id) REFERENCES documents (id)
                    )
                """)
                
                # Create indexes
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_document_status ON documents(status)")
                cursor.execute("CREATE INDEX IF NOT EXISTS idx_chunk_document_id ON document_chunks(document_id)")
                
                conn.commit()
                logger.info("Database initialized successfully")
                
        except Exception as e:
            logger.error(f"Error initializing database: {str(e)}")
            raise
    
    def save_document(self, document: Document) -> bool:
        """Save document to database"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                cursor.execute("""
                    INSERT OR REPLACE INTO documents 
                    (id, filename, original_filename, file_path, file_size, document_type, 
                     status, upload_time, processed_time, chunk_count, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    document.id,
                    document.filename,
                    document.original_filename,
                    document.file_path,
                    document.file_size,
                    document.document_type.value,
                    document.status.value,
                    document.upload_time.isoformat(),
                    document.processed_time.isoformat() if document.processed_time else None,
                    document.chunk_count,
                    json.dumps(document.metadata)
                ))
                
                conn.commit()
                return True
                
        except Exception as e:
            logger.error(f"Error saving document {document.id}: {str(e)}")
            return False
    
    def save_chunks(self, chunks: List[DocumentChunk]) -> bool:
        """Save document chunks to database"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                chunk_data = []
                for chunk in chunks:
                    chunk_data.append((
                        chunk.id,
                        chunk.document_id,
                        chunk.content,
                        chunk.chunk_index,
                        chunk.start_char,
                        chunk.end_char,
                        json.dumps(chunk.metadata)
                    ))
                
                cursor.executemany("""
                    INSERT OR REPLACE INTO document_chunks 
                    (id, document_id, content, chunk_index, start_char, end_char, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                """, chunk_data)
                
                conn.commit()
                return True
                
        except Exception as e:
            logger.error(f"Error saving chunks: {str(e)}")
            return False
    
    def get_document(self, document_id: str) -> Optional[Document]:
        """Get document by ID"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                cursor.execute("SELECT * FROM documents WHERE id = ?", (document_id,))
                row = cursor.fetchone()
                
                if row:
                    return self._row_to_document(row)
                return None
                
        except Exception as e:
            logger.error(f"Error getting document {document_id}: {str(e)}")
            return None
    
    def get_all_documents(self) -> List[Document]:
        """Get all documents"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                cursor.execute("SELECT * FROM documents ORDER BY upload_time DESC")
                rows = cursor.fetchall()
                
                return [self._row_to_document(row) for row in rows]
                
        except Exception as e:
            logger.error(f"Error getting all documents: {str(e)}")
            return []
    
    def get_document_chunks(self, document_id: str) -> List[DocumentChunk]:
        """Get all chunks for a document"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                cursor.execute("""
                    SELECT * FROM document_chunks 
                    WHERE document_id = ? 
                    ORDER BY chunk_index
                """, (document_id,))
                rows = cursor.fetchall()
                
                return [self._row_to_chunk(row) for row in rows]
                
        except Exception as e:
            logger.error(f"Error getting chunks for document {document_id}: {str(e)}")
            return []
    
    def delete_document(self, document_id: str) -> bool:
        """Delete document and its chunks"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                # Delete chunks first
                cursor.execute("DELETE FROM document_chunks WHERE document_id = ?", (document_id,))
                
                # Delete document
                cursor.execute("DELETE FROM documents WHERE id = ?", (document_id,))
                
                conn.commit()
                return True
                
        except Exception as e:
            logger.error(f"Error deleting document {document_id}: {str(e)}")
            return False
    
    def update_document_status(self, document_id: str, status: DocumentStatus) -> bool:
        """Update document status"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                cursor.execute("""
                    UPDATE documents 
                    SET status = ?, processed_time = ?
                    WHERE id = ?
                """, (status.value, datetime.now().isoformat(), document_id))
                
                conn.commit()
                return True
                
        except Exception as e:
            logger.error(f"Error updating document status {document_id}: {str(e)}")
            return False
    
    def get_documents_by_status(self, status: DocumentStatus) -> List[Document]:
        """Get documents by status"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                cursor.execute("""
                    SELECT * FROM documents 
                    WHERE status = ? 
                    ORDER BY upload_time DESC
                """, (status.value,))
                rows = cursor.fetchall()
                
                return [self._row_to_document(row) for row in rows]
                
        except Exception as e:
            logger.error(f"Error getting documents by status {status}: {str(e)}")
            return []
    
    def get_stats(self) -> Dict[str, Any]:
        """Get database statistics"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                # Document counts by status
                cursor.execute("""
                    SELECT status, COUNT(*) 
                    FROM documents 
                    GROUP BY status
                """)
                status_counts = dict(cursor.fetchall())
                
                # Total chunks
                cursor.execute("SELECT COUNT(*) FROM document_chunks")
                total_chunks = cursor.fetchone()[0]
                
                # Total file size
                cursor.execute("SELECT SUM(file_size) FROM documents")
                total_size = cursor.fetchone()[0] or 0
                
                return {
                    "total_documents": sum(status_counts.values()),
                    "documents_by_status": status_counts,
                    "total_chunks": total_chunks,
                    "total_file_size_mb": total_size / (1024 * 1024)
                }
                
        except Exception as e:
            logger.error(f"Error getting database stats: {str(e)}")
            return {}
    
    def _row_to_document(self, row) -> Document:
        """Convert database row to Document object"""
        return Document(
            id=row[0],
            filename=row[1],
            original_filename=row[2],
            file_path=row[3],
            file_size=row[4],
            document_type=DocumentType(row[5]),
            status=DocumentStatus(row[6]),
            upload_time=datetime.fromisoformat(row[7]),
            processed_time=datetime.fromisoformat(row[8]) if row[8] else None,
            chunk_count=row[9],
            metadata=json.loads(row[10]) if row[10] else {}
        )
    
    def _row_to_chunk(self, row) -> DocumentChunk:
        """Convert database row to DocumentChunk object"""
        return DocumentChunk(
            id=row[0],
            document_id=row[1],
            content=row[2],
            chunk_index=row[3],
            start_char=row[4],
            end_char=row[5],
            metadata=json.loads(row[6]) if row[6] else {}
        )