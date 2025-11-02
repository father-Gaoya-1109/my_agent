"""
Hybrid retrieval service combining vector search and BM25
"""
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict
import numpy as np
from loguru import logger

from backend.models import SearchResult
from backend.services.embedding_service import EmbeddingService
from backend.services.bm25_service import BM25Service
from config import settings

class HybridRetrievalService:
    """Combines vector search and BM25 for improved retrieval"""
    
    def __init__(self):
        self.embedding_service = EmbeddingService()
        self.bm25_service = BM25Service()
        self.vector_weight = settings.VECTOR_WEIGHT
        self.bm25_weight = settings.BM25_WEIGHT
        
    async def initialize(self):
        """Initialize both retrieval services"""
        try:
            await self.embedding_service.initialize()
            await self.bm25_service.initialize()
            logger.info("Hybrid retrieval service initialized successfully")
        except Exception as e:
            logger.error(f"Error initializing hybrid retrieval service: {str(e)}")
            raise
    
    async def add_chunks(self, chunks):
        """Add chunks to both retrieval systems"""
        try:
            await self.embedding_service.add_chunks(chunks)
            await self.bm25_service.add_chunks(chunks)
            logger.info(f"Added {len(chunks)} chunks to hybrid retrieval system")
        except Exception as e:
            logger.error(f"Error adding chunks to hybrid retrieval: {str(e)}")
            raise
    
    async def search(self, query: str, top_k: int = None) -> List[SearchResult]:
        """Perform hybrid search combining vector and BM25 results"""
        try:
            if top_k is None:
                top_k = settings.TOP_K_RETRIEVAL
            
            # Get results from both systems
            vector_results = await self.embedding_service.search(query, top_k * 2)
            bm25_results = await self.bm25_service.search(query, top_k * 2)
            
            # Combine and rerank results
            combined_results = self._combine_results(vector_results, bm25_results)
            
            # Return top-k results
            return combined_results[:top_k]
            
        except Exception as e:
            logger.error(f"Error in hybrid search: {str(e)}")
            return []
    
    def _combine_results(self, vector_results: List[SearchResult], 
                        bm25_results: List[SearchResult]) -> List[SearchResult]:
        """Combine and rerank results from vector and BM25 search"""
        try:
            # Normalize scores
            vector_scores = self._normalize_scores([r.score for r in vector_results])
            bm25_scores = self._normalize_scores([r.score for r in bm25_results])
            
            # Create score maps
            vector_score_map = {r.chunk_id: score for r, score in zip(vector_results, vector_scores)}
            bm25_score_map = {r.chunk_id: score for r, score in zip(bm25_results, bm25_scores)}
            
            # Collect all unique chunks
            all_chunks = {}
            
            # Add vector results
            for result in vector_results:
                all_chunks[result.chunk_id] = result
            
            # Add BM25 results
            for result in bm25_results:
                if result.chunk_id not in all_chunks:
                    all_chunks[result.chunk_id] = result
            
            # Calculate hybrid scores
            hybrid_results = []
            for chunk_id, result in all_chunks.items():
                vector_score = vector_score_map.get(chunk_id, 0.0)
                bm25_score = bm25_score_map.get(chunk_id, 0.0)
                
                # Weighted combination
                hybrid_score = (self.vector_weight * vector_score + 
                              self.bm25_weight * bm25_score)
                
                # Create new result with hybrid score
                hybrid_result = SearchResult(
                    chunk_id=result.chunk_id,
                    document_id=result.document_id,
                    document_name=result.document_name,
                    content=result.content,
                    score=hybrid_score,
                    metadata={
                        **result.metadata,
                        'vector_score': vector_score,
                        'bm25_score': bm25_score,
                        'hybrid_score': hybrid_score
                    }
                )
                hybrid_results.append(hybrid_result)
            
            # Sort by hybrid score
            hybrid_results.sort(key=lambda x: x.score, reverse=True)
            
            logger.info(f"Combined {len(vector_results)} vector + {len(bm25_results)} BM25 results into {len(hybrid_results)} hybrid results")
            
            return hybrid_results
            
        except Exception as e:
            logger.error(f"Error combining search results: {str(e)}")
            return vector_results + bm25_results  # Fallback to concatenation
    
    def _normalize_scores(self, scores: List[float]) -> List[float]:
        """Normalize scores to [0, 1] range using min-max normalization"""
        if not scores:
            return []
        
        scores = np.array(scores)
        min_score = scores.min()
        max_score = scores.max()
        
        if max_score == min_score:
            return [1.0] * len(scores)
        
        normalized = (scores - min_score) / (max_score - min_score)
        return normalized.tolist()
    
    async def remove_document(self, document_id: str):
        """Remove document from both retrieval systems"""
        try:
            await self.embedding_service.remove_document(document_id)
            await self.bm25_service.remove_document(document_id)
            logger.info(f"Removed document {document_id} from hybrid retrieval system")
        except Exception as e:
            logger.error(f"Error removing document from hybrid retrieval: {str(e)}")
            raise
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get statistics from both retrieval systems"""
        try:
            vector_stats = await self.embedding_service.get_stats()
            bm25_stats = await self.bm25_service.get_stats()
            
            return {
                "vector_search": vector_stats,
                "bm25_search": bm25_stats,
                "weights": {
                    "vector_weight": self.vector_weight,
                    "bm25_weight": self.bm25_weight
                }
            }
        except Exception as e:
            logger.error(f"Error getting hybrid retrieval stats: {str(e)}")
            return {}
    
    async def update_weights(self, vector_weight: float, bm25_weight: float):
        """Update the weights for hybrid scoring"""
        try:
            # Normalize weights to sum to 1
            total_weight = vector_weight + bm25_weight
            if total_weight > 0:
                self.vector_weight = vector_weight / total_weight
                self.bm25_weight = bm25_weight / total_weight
            else:
                self.vector_weight = 0.7
                self.bm25_weight = 0.3
            
            logger.info(f"Updated hybrid weights: vector={self.vector_weight:.2f}, bm25={self.bm25_weight:.2f}")
            
        except Exception as e:
            logger.error(f"Error updating hybrid weights: {str(e)}")
            raise