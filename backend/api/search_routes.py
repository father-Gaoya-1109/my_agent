"""
Search and QA API routes
"""
from typing import List, Optional
from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel
from loguru import logger

from backend.models import SearchResult, QAResult
from backend.services import ThreeRoundRetrievalService

router = APIRouter(prefix="/search", tags=["search"])

# Global service (will be initialized in main.py)
retrieval_service: ThreeRoundRetrievalService = None

def init_service(service: ThreeRoundRetrievalService):
    """Initialize service for this module"""
    global retrieval_service
    retrieval_service = service

class SearchRequest(BaseModel):
    query: str
    top_k: Optional[int] = None

class QARequest(BaseModel):
    question: str

@router.post("/simple", response_model=List[dict])
async def simple_search(request: SearchRequest):
    """Perform simple hybrid search without three-round mechanism"""
    try:
        if not request.query.strip():
            raise HTTPException(status_code=400, detail="Query cannot be empty")
        
        results = await retrieval_service.simple_search(request.query, request.top_k)
        
        return [
            {
                "chunk_id": result.chunk_id,
                "document_id": result.document_id,
                "document_name": result.document_name,
                "content": result.content,
                "score": result.score,
                "metadata": result.metadata
            }
            for result in results
        ]
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in simple search: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.post("/qa", response_model=dict)
async def question_answering(request: QARequest):
    """Answer question using three-round retrieval mechanism"""
    try:
        if not request.question.strip():
            raise HTTPException(status_code=400, detail="Question cannot be empty")
        
        result = await retrieval_service.answer_question(request.question)
        
        return {
            "question": result.question,
            "answer": result.answer,
            "confidence": result.confidence,
            "processing_time": result.processing_time,
            "retrieval_rounds": result.retrieval_rounds,
            "sources": [
                {
                    "chunk_id": source.chunk_id,
                    "document_id": source.document_id,
                    "document_name": source.document_name,
                    "content": source.content,
                    "score": source.score,
                    "metadata": source.metadata
                }
                for source in result.sources
            ]
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in question answering: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.get("/stats")
async def get_search_stats():
    """Get search system statistics"""
    try:
        stats = await retrieval_service.get_stats()
        return stats
        
    except Exception as e:
        logger.error(f"Error getting search stats: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.post("/config/weights")
async def update_hybrid_weights(vector_weight: float = Query(..., ge=0, le=1), 
                               bm25_weight: float = Query(..., ge=0, le=1)):
    """Update hybrid search weights"""
    try:
        if vector_weight + bm25_weight == 0:
            raise HTTPException(status_code=400, detail="At least one weight must be greater than 0")
        
        await retrieval_service.hybrid_retrieval.update_weights(vector_weight, bm25_weight)
        
        return {
            "message": "Weights updated successfully",
            "vector_weight": retrieval_service.hybrid_retrieval.vector_weight,
            "bm25_weight": retrieval_service.hybrid_retrieval.bm25_weight
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error updating hybrid weights: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")

@router.post("/config/rounds")
async def update_round_config(round1_k: Optional[int] = Query(None, ge=1),
                             round2_k: Optional[int] = Query(None, ge=1),
                             round3_k: Optional[int] = Query(None, ge=1)):
    """Update three-round retrieval configuration"""
    try:
        await retrieval_service.update_round_config(round1_k, round2_k, round3_k)
        
        return {
            "message": "Round configuration updated successfully",
            "round1_top_k": retrieval_service.round1_top_k,
            "round2_top_k": retrieval_service.round2_top_k,
            "round3_top_k": retrieval_service.round3_top_k
        }
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error updating round configuration: {str(e)}")
        raise HTTPException(status_code=500, detail="Internal server error")