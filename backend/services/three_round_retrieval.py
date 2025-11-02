"""
Three-round retrieval mechanism for improved recall and answer consistency
"""
import time
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict
from loguru import logger

from backend.models import SearchResult, QAResult
from backend.services.hybrid_retrieval import HybridRetrievalService
from backend.services.llm_service import LLMService
from config import settings

class ThreeRoundRetrievalService:
    """Implements three-round retrieval mechanism for enhanced QA performance"""
    
    def __init__(self):
        self.hybrid_retrieval = HybridRetrievalService()
        self.llm_service = LLMService()
        self.round1_top_k = settings.ROUND1_TOP_K
        self.round2_top_k = settings.ROUND2_TOP_K
        self.round3_top_k = settings.ROUND3_TOP_K
        
    async def initialize(self):
        """Initialize all services"""
        try:
            await self.hybrid_retrieval.initialize()
            await self.llm_service.initialize()
            logger.info("Three-round retrieval service initialized successfully")
        except Exception as e:
            logger.error(f"Error initializing three-round retrieval service: {str(e)}")
            raise
    
    async def add_chunks(self, chunks):
        """Add chunks to the retrieval system"""
        await self.hybrid_retrieval.add_chunks(chunks)
    
    async def answer_question(self, question: str) -> QAResult:
        """Answer question using three-round retrieval mechanism"""
        start_time = time.time()
        
        try:
            logger.info(f"Starting three-round retrieval for question: {question[:100]}...")
            
            # Round 1: Initial retrieval with query expansion
            round1_results = await self._round1_retrieval(question)
            logger.info(f"Round 1: Retrieved {len(round1_results)} results")
            
            # Round 2: LLM-guided refinement
            round2_results = await self._round2_refinement(question, round1_results)
            logger.info(f"Round 2: Refined to {len(round2_results)} results")
            
            # Round 3: Final reranking and answer generation
            final_answer, final_sources, confidence = await self._round3_generation(
                question, round2_results
            )
            logger.info(f"Round 3: Generated final answer with confidence {confidence:.2f}")
            
            processing_time = time.time() - start_time
            
            return QAResult(
                question=question,
                answer=final_answer,
                sources=final_sources,
                confidence=confidence,
                processing_time=processing_time,
                retrieval_rounds=3
            )
            
        except Exception as e:
            logger.error(f"Error in three-round retrieval: {str(e)}")
            processing_time = time.time() - start_time
            
            return QAResult(
                question=question,
                answer="I apologize, but I encountered an error while processing your question.",
                sources=[],
                confidence=0.0,
                processing_time=processing_time,
                retrieval_rounds=0
            )
    
    async def _round1_retrieval(self, question: str) -> List[SearchResult]:
        """Round 1: Initial retrieval with query expansion"""
        try:
            # Generate expanded queries
            expanded_queries = await self.llm_service.generate_query_expansion(question)
            logger.info(f"Generated {len(expanded_queries)} expanded queries")
            
            # Retrieve results for each expanded query
            all_results = []
            seen_chunks = set()
            
            for query in expanded_queries:
                results = await self.hybrid_retrieval.search(query, self.round1_top_k // len(expanded_queries))
                
                # Deduplicate results
                for result in results:
                    if result.chunk_id not in seen_chunks:
                        seen_chunks.add(result.chunk_id)
                        all_results.append(result)
            
            # Sort by score and return top results
            all_results.sort(key=lambda x: x.score, reverse=True)
            return all_results[:self.round1_top_k]
            
        except Exception as e:
            logger.error(f"Error in round 1 retrieval: {str(e)}")
            # Fallback to simple search
            return await self.hybrid_retrieval.search(question, self.round1_top_k)
    
    async def _round2_refinement(self, question: str, 
                                round1_results: List[SearchResult]) -> List[SearchResult]:
        """Round 2: LLM-guided refinement and filtering"""
        try:
            if not round1_results:
                return []
            
            # Extract passages for LLM reranking
            passages = [result.content for result in round1_results]
            
            # Use LLM to rerank passages
            reranked_indices = await self.llm_service.rerank_passages(question, passages)
            
            # Reorder results based on LLM ranking
            reranked_results = []
            for idx in reranked_indices:
                if idx < len(round1_results):
                    result = round1_results[idx]
                    # Update score to reflect LLM ranking
                    result.score = result.score * (1.0 - idx * 0.05)  # Slight penalty for lower ranks
                    reranked_results.append(result)
            
            # Extract keywords from question for additional filtering
            keywords = await self.llm_service.extract_keywords(question)
            
            # Score results based on keyword presence
            for result in reranked_results:
                keyword_score = 0
                content_lower = result.content.lower()
                for keyword in keywords:
                    if keyword.lower() in content_lower:
                        keyword_score += 1
                
                # Boost score based on keyword matches
                if keywords:
                    keyword_boost = keyword_score / len(keywords) * 0.1
                    result.score += keyword_boost
            
            # Sort by updated scores and return top results
            reranked_results.sort(key=lambda x: x.score, reverse=True)
            return reranked_results[:self.round2_top_k]
            
        except Exception as e:
            logger.error(f"Error in round 2 refinement: {str(e)}")
            return round1_results[:self.round2_top_k]
    
    async def _round3_generation(self, question: str, 
                                round2_results: List[SearchResult]) -> Tuple[str, List[SearchResult], float]:
        """Round 3: Final reranking and answer generation"""
        try:
            if not round2_results:
                return "I couldn't find relevant information to answer your question.", [], 0.0
            
            # Select top passages for answer generation
            top_results = round2_results[:self.round3_top_k]
            passages = [result.content for result in top_results]
            
            # Generate answer using LLM
            answer = await self.llm_service.generate_answer(question, passages)
            
            # Assess answer quality
            context = "\n".join(passages)
            confidence = await self.llm_service.assess_answer_quality(question, answer, context)
            
            # If confidence is low, try with fewer but higher-quality passages
            if confidence < 0.6 and len(top_results) > 3:
                logger.info("Low confidence, retrying with top 3 passages")
                top_3_passages = passages[:3]
                answer = await self.llm_service.generate_answer(question, top_3_passages)
                confidence = await self.llm_service.assess_answer_quality(question, answer, "\n".join(top_3_passages))
                top_results = top_results[:3]
            
            # Add metadata to sources
            for i, result in enumerate(top_results):
                result.metadata.update({
                    'final_rank': i + 1,
                    'used_in_answer': True,
                    'confidence_contribution': confidence / len(top_results)
                })
            
            return answer, top_results, confidence
            
        except Exception as e:
            logger.error(f"Error in round 3 generation: {str(e)}")
            return "I encountered an error while generating the answer.", round2_results[:3], 0.0
    
    async def simple_search(self, query: str, top_k: int = None) -> List[SearchResult]:
        """Simple search without three-round mechanism (for comparison)"""
        try:
            return await self.hybrid_retrieval.search(query, top_k or settings.TOP_K_RETRIEVAL)
        except Exception as e:
            logger.error(f"Error in simple search: {str(e)}")
            return []
    
    async def remove_document(self, document_id: str):
        """Remove document from retrieval system"""
        await self.hybrid_retrieval.remove_document(document_id)
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get statistics from the retrieval system"""
        try:
            hybrid_stats = await self.hybrid_retrieval.get_stats()
            
            return {
                "retrieval_system": hybrid_stats,
                "three_round_config": {
                    "round1_top_k": self.round1_top_k,
                    "round2_top_k": self.round2_top_k,
                    "round3_top_k": self.round3_top_k
                }
            }
        except Exception as e:
            logger.error(f"Error getting three-round retrieval stats: {str(e)}")
            return {}
    
    async def update_round_config(self, round1_k: int = None, round2_k: int = None, round3_k: int = None):
        """Update the configuration for three-round retrieval"""
        try:
            if round1_k is not None:
                self.round1_top_k = max(1, round1_k)
            if round2_k is not None:
                self.round2_top_k = max(1, round2_k)
            if round3_k is not None:
                self.round3_top_k = max(1, round3_k)
            
            logger.info(f"Updated three-round config: R1={self.round1_top_k}, R2={self.round2_top_k}, R3={self.round3_top_k}")
            
        except Exception as e:
            logger.error(f"Error updating three-round config: {str(e)}")
            raise