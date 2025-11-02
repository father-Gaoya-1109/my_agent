"""
Document management API routes
"""
import os
import uuid
import shutil
from pathlib import Path
from typing import List, Optional
from datetime import datetime
from fastapi import APIRouter, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse
from loguru import logger

from backend.models import Document, DocumentStatus, DocumentType
from backend.core import DatabaseManager
from backend.services import DocumentProcessor, ThreeRoundRetrievalService
from config import settings

router = APIRouter(prefix="/documents", tags=["documents"])

# Global services (will be initialized in main.py)
db_manager: DatabaseManager = None
document_processor: DocumentProcessor = None
retrieval_service: ThreeRoundRetrievalService = None

def init_services(db: DatabaseManager, processor: DocumentProcessor, retrieval: ThreeRoundRetrievalService):
    """Initialize services for this module"""
    global db_manager, document_processor, retrieval_service
    db_manager = db
    document_processor = processor
    retrieval_service = retrieval

@router.post("/upload", response_model=dict)
async def upload_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...)
):
    """Upload a document for processing"""
    try:
        # Validate file
        if not file.filename:
            raise HTTPException(status_code=400, detail="No file provided")
        
        file_extension = Path(file.filename).suffix.lower()
        if file_extension not in settings.SUPPORTED_FORMATS:
            raise HTTPException(
                status_code=400, 
                detail=f"Unsupported file format. Supported formats: {settings.SUPPORTED_FORMATS}"
            )
        
        # Check file size
        content = await file.read()
        if len(content) > settings.MAX_FILE_SIZE:
            raise HTTPException(
                status_code=400,
                detail=f"File too large. Maximum size: {settings.MAX_FILE_SIZE / (1024*1024):.1f}MB"
            )
        
        # Generate unique filename
        document_id = str(uuid.uuid4())
        safe_filename = f"{document_id}_{file.filename}"
        file_path = settings.DOCUMENTS_DIR / safe_filename
        
        # Save file
        with open(file_path, "wb") as f:
            f.write(content)
        
        # Create document record
        document = Document(
            id=document_id,
            filename=safe_filename,
            original_filename=file.filename,
            file_path=str(file_path),
            file_size=len(content),
            document_type=DocumentType(file_extension[1:]),
            status=DocumentStatus.UPLOADED,
            upload_time=datetime.now()
        )
        
        # Save to database
        if not db_manager.save_document(document):
            raise HTTPException(status_code=500, detail="Failed to save document to database")
        
        # Process document in background
        background_tasks.add_task(process_document_background, document_id)
        
        logger.info(f"Document uploaded successfully: {file.filename}")
        
        return {
            "document_id": document_id,
            "filename": file.filename,
            "status": "uploaded",
            "message": "Document uploaded successfully and is being processed"
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error uploading document: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")

async def process_document_background(document_id: str):
    """Background task to process uploaded document"""
    try:
        logger.info(f"Starting background processing for document {document_id}")
        
        # Get document from database
        document = db_manager.get_document(document_id)
        if not document:
            logger.error(f"Document {document_id} not found in database")
            return
        
        # Update status to processing
        db_manager.update_document_status(document_id, DocumentStatus.PROCESSING)
        
        # Process document
        document, chunks = await document_processor.process_document(
            document.file_path, 
            document.original_filename
        )
        
        # Save chunks to database
        if chunks:
            db_manager.save_chunks(chunks)
            
            # Add chunks to retrieval system
            await retrieval_service.add_chunks(chunks)
        
        # Update document in database
        document.status = DocumentStatus.PROCESSED
        db_manager.save_document(document)
        
        logger.info(f"Document {document_id} processed successfully with {len(chunks)} chunks")
        
    except Exception as e:
        logger.error(f"Error processing document {document_id}: {str(e)}")
        # Update status to failed
        db_manager.update_document_status(document_id, DocumentStatus.FAILED)

@router.get("/", response_model=List[dict])
async def get_documents(status: Optional[str] = None):
    """Get all documents or filter by status"""
    try:
        if status:
            try:
                status_enum = DocumentStatus(status)
                documents = db_manager.get_documents_by_status(status_enum)
            except ValueError:
                raise HTTPException(status_code=400, detail=f"Invalid status: {status}")
        else:
            documents = db_manager.get_all_documents()
        
        return [
            {
                "id": doc.id,
                "filename": doc.original_filename,
                "file_size": doc.file_size,
                "document_type": doc.document_type.value,
                "status": doc.status.value,
                "upload_time": doc.upload_time.isoformat(),
                "processed_time": doc.processed_time.isoformat() if doc.processed_time else None,
                "chunk_count": doc.chunk_count
            }
            for doc in documents
        ]
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting documents: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.get("/{document_id}", response_model=dict)
async def get_document(document_id: str):
    """Get document details by ID"""
    try:
        document = db_manager.get_document(document_id)
        if not document:
            raise HTTPException(status_code=404, detail="Document not found")
        
        return {
            "id": document.id,
            "filename": document.original_filename,
            "file_size": document.file_size,
            "document_type": document.document_type.value,
            "status": document.status.value,
            "upload_time": document.upload_time.isoformat(),
            "processed_time": document.processed_time.isoformat() if document.processed_time else None,
            "chunk_count": document.chunk_count,
            "metadata": document.metadata
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting document {document_id}: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.delete("/{document_id}")
async def delete_document(document_id: str):
    """Delete a document and its chunks"""
    try:
        # Get document first
        document = db_manager.get_document(document_id)
        if not document:
            raise HTTPException(status_code=404, detail="Document not found")
        
        # Remove from retrieval system
        await retrieval_service.remove_document(document_id)
        
        # Delete from database
        if not db_manager.delete_document(document_id):
            raise HTTPException(status_code=500, detail="Failed to delete document from database")
        
        # Delete file
        try:
            file_path = Path(document.file_path)
            if file_path.exists():
                file_path.unlink()
        except Exception as e:
            logger.warning(f"Could not delete file {document.file_path}: {str(e)}")
        
        logger.info(f"Document {document_id} deleted successfully")
        
        return {"message": "Document deleted successfully"}
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error deleting document {document_id}: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.get("/{document_id}/chunks", response_model=List[dict])
async def get_document_chunks(document_id: str):
    """Get all chunks for a document"""
    try:
        # Check if document exists
        document = db_manager.get_document(document_id)
        if not document:
            raise HTTPException(status_code=404, detail="Document not found")
        
        chunks = db_manager.get_document_chunks(document_id)
        
        return [
            {
                "id": chunk.id,
                "content": chunk.content,
                "chunk_index": chunk.chunk_index,
                "start_char": chunk.start_char,
                "end_char": chunk.end_char,
                "metadata": chunk.metadata
            }
            for chunk in chunks
        ]
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting chunks for document {document_id}: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.get("/stats/overview")
async def get_document_stats():
    """Get document statistics"""
    try:
        db_stats = db_manager.get_stats()
        retrieval_stats = await retrieval_service.get_stats()
        
        return {
            "database": db_stats,
            "retrieval_system": retrieval_stats
        }
        
    except Exception as e:
        logger.error(f"Error getting document stats: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")