"""
BM25 service for keyword-based document retrieval
"""
import pickle
import jieba
from typing import List, Dict, Any, Optional
from pathlib import Path
from rank_bm25 import BM25Okapi
from loguru import logger

from backend.models import DocumentChunk, SearchResult
from config import settings

class BM25Service:
    """Handles BM25 keyword-based search"""
    
    def __init__(self):
        self.bm25 = None
        self.chunks = []  # Store chunk objects
        self.tokenized_corpus = []
        self.bm25_path = settings.INDEXES_DIR / "bm25_index.pkl"
        self.chunks_path = settings.INDEXES_DIR / "bm25_chunks.pkl"
        
    async def initialize(self):
        """Initialize BM25 service and load existing index"""
        try:
            # Initialize jieba for Chinese text segmentation
            jieba.initialize()
            
            # Load existing index if available
            await self._load_index()
            
            logger.info("BM25 service initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing BM25 service: {str(e)}")
            raise
    
    async def add_chunks(self, chunks: List[DocumentChunk]) -> None:
        """Add document chunks to BM25 index"""
        try:
            if not chunks:
                return
            
            logger.info(f"Adding {len(chunks)} chunks to BM25 index")
            
            # Tokenize new chunks
            new_tokenized = []
            for chunk in chunks:
                tokens = self._tokenize_text(chunk.content)
                new_tokenized.append(tokens)
            
            # Add to existing data
            self.chunks.extend(chunks)
            self.tokenized_corpus.extend(new_tokenized)
            
            # Rebuild BM25 index
            if self.tokenized_corpus:
                self.bm25 = BM25Okapi(self.tokenized_corpus)
            
            # Save index
            await self._save_index()
            
            logger.info(f"Successfully added {len(chunks)} chunks to BM25 index")
            
        except Exception as e:
            logger.error(f"Error adding chunks to BM25 index: {str(e)}")
            raise
    
    async def search(self, query: str, top_k: int = None) -> List[SearchResult]:
        """Search using BM25 keyword matching"""
        try:
            if self.bm25 is None or not self.chunks:
                logger.warning("BM25 index is empty")
                return []
            
            if top_k is None:
                top_k = settings.TOP_K_RETRIEVAL
            
            # Tokenize query
            query_tokens = self._tokenize_text(query)
            
            # Get BM25 scores
            scores = self.bm25.get_scores(query_tokens)
            
            # Get top-k results
            top_indices = scores.argsort()[-top_k:][::-1]
            
            # Convert to SearchResult objects
            results = []
            for idx in top_indices:
                if idx < len(self.chunks) and scores[idx] > 0:
                    chunk = self.chunks[idx]
                    result = SearchResult(
                        chunk_id=chunk.id,
                        document_id=chunk.document_id,
                        document_name=f"Document_{chunk.document_id[:8]}",
                        content=chunk.content,
                        score=float(scores[idx]),
                        metadata=chunk.metadata
                    )
                    results.append(result)
            
            logger.info(f"BM25 search returned {len(results)} results for query: {query[:50]}...")
            return results
            
        except Exception as e:
            logger.error(f"Error in BM25 search: {str(e)}")
            return []
    
    def _tokenize_text(self, text: str) -> List[str]:
        """Tokenize text for BM25 processing"""
        try:
            # Use jieba for Chinese text segmentation
            tokens = list(jieba.cut(text, cut_all=False))
            
            # Filter out empty tokens and punctuation
            filtered_tokens = []
            for token in tokens:
                token = token.strip()
                if len(token) > 1 and not token.isspace():
                    # Keep Chinese characters, English words, and numbers
                    if any(char.isalnum() or '\u4e00' <= char <= '\u9fff' for char in token):
                        filtered_tokens.append(token.lower())
            
            return filtered_tokens
            
        except Exception as e:
            logger.error(f"Error tokenizing text: {str(e)}")
            return []
    
    async def _load_index(self):
        """Load existing BM25 index and chunks"""
        try:
            if self.bm25_path.exists() and self.chunks_path.exists():
                logger.info("Loading existing BM25 index")
                
                # Load BM25 index
                with open(self.bm25_path, 'rb') as f:
                    index_data = pickle.load(f)
                    self.bm25 = index_data['bm25']
                    self.tokenized_corpus = index_data['tokenized_corpus']
                
                # Load chunks
                with open(self.chunks_path, 'rb') as f:
                    self.chunks = pickle.load(f)
                
                logger.info(f"Loaded BM25 index with {len(self.chunks)} chunks")
            else:
                logger.info("No existing BM25 index found, will create new one")
                
        except Exception as e:
            logger.error(f"Error loading BM25 index: {str(e)}")
            # Initialize empty structures
            self.bm25 = None
            self.chunks = []
            self.tokenized_corpus = []
    
    async def _save_index(self):
        """Save BM25 index and chunks"""
        try:
            # Ensure directory exists
            self.bm25_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Save BM25 index
            index_data = {
                'bm25': self.bm25,
                'tokenized_corpus': self.tokenized_corpus
            }
            with open(self.bm25_path, 'wb') as f:
                pickle.dump(index_data, f)
            
            # Save chunks
            with open(self.chunks_path, 'wb') as f:
                pickle.dump(self.chunks, f)
            
            logger.info("BM25 index and chunks saved successfully")
            
        except Exception as e:
            logger.error(f"Error saving BM25 index: {str(e)}")
            raise
    
    async def remove_document(self, document_id: str):
        """Remove all chunks of a document from BM25 index"""
        try:
            # Find indices to remove
            indices_to_remove = []
            for i, chunk in enumerate(self.chunks):
                if chunk.document_id == document_id:
                    indices_to_remove.append(i)
            
            if not indices_to_remove:
                logger.warning(f"No chunks found for document {document_id}")
                return
            
            # Remove chunks and tokenized corpus (in reverse order to maintain indices)
            for idx in sorted(indices_to_remove, reverse=True):
                del self.chunks[idx]
                del self.tokenized_corpus[idx]
            
            # Rebuild BM25 index
            if self.tokenized_corpus:
                self.bm25 = BM25Okapi(self.tokenized_corpus)
            else:
                self.bm25 = None
            
            # Save updated index
            await self._save_index()
            
            logger.info(f"Removed {len(indices_to_remove)} chunks for document {document_id}")
            
        except Exception as e:
            logger.error(f"Error removing document from BM25 index: {str(e)}")
            raise
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the BM25 index"""
        return {
            "total_chunks": len(self.chunks),
            "vocabulary_size": len(self.bm25.idf) if self.bm25 else 0,
            "index_size_mb": self.bm25_path.stat().st_size / (1024 * 1024) if self.bm25_path.exists() else 0
        }