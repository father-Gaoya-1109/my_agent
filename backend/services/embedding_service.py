"""
Embedding service for generating and managing document embeddings
"""
import os
import pickle
import numpy as np
from typing import List, Dict, Any, Optional
from pathlib import Path

import faiss
from sentence_transformers import SentenceTransformer
from loguru import logger

from backend.models import DocumentChunk, SearchResult
from config import settings

class EmbeddingService:
    """Handles document embeddings and vector search"""
    
    def __init__(self):
        self.model = None
        self.index = None
        self.chunk_metadata = {}  # Maps index position to chunk metadata
        self.model_name = settings.EMBEDDING_MODEL
        self.dimension = settings.EMBEDDING_DIMENSION
        self.index_path = settings.INDEXES_DIR / "faiss_index.bin"
        self.metadata_path = settings.INDEXES_DIR / "chunk_metadata.pkl"
        
    async def initialize(self):
        """Initialize the embedding model and load existing index"""
        try:
            logger.info(f"Loading embedding model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            
            # Load existing index if available
            await self._load_index()
            
            logger.info("Embedding service initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing embedding service: {str(e)}")
            raise
    
    async def add_chunks(self, chunks: List[DocumentChunk]) -> None:
        """Add document chunks to the vector index"""
        try:
            if not chunks:
                return
            
            logger.info(f"Adding {len(chunks)} chunks to vector index")
            
            # Generate embeddings
            texts = [chunk.content for chunk in chunks]
            embeddings = self.model.encode(texts, show_progress_bar=True)
            
            # Initialize index if not exists
            if self.index is None:
                self.index = faiss.IndexFlatIP(self.dimension)  # Inner product for cosine similarity
            
            # Normalize embeddings for cosine similarity
            faiss.normalize_L2(embeddings)
            
            # Add to index
            start_idx = self.index.ntotal
            self.index.add(embeddings.astype(np.float32))
            
            # Update metadata
            for i, chunk in enumerate(chunks):
                self.chunk_metadata[start_idx + i] = {
                    'chunk_id': chunk.id,
                    'document_id': chunk.document_id,
                    'content': chunk.content,
                    'chunk_index': chunk.chunk_index,
                    'metadata': chunk.metadata
                }
            
            # Save index and metadata
            await self._save_index()
            
            logger.info(f"Successfully added {len(chunks)} chunks to vector index")
            
        except Exception as e:
            logger.error(f"Error adding chunks to vector index: {str(e)}")
            raise
    
    async def search(self, query: str, top_k: int = None) -> List[SearchResult]:
        """Search for similar chunks using vector similarity"""
        try:
            if self.index is None or self.index.ntotal == 0:
                logger.warning("Vector index is empty")
                return []
            
            if top_k is None:
                top_k = settings.TOP_K_RETRIEVAL
            
            # Generate query embedding
            query_embedding = self.model.encode([query])
            faiss.normalize_L2(query_embedding)
            
            # Search
            scores, indices = self.index.search(query_embedding.astype(np.float32), top_k)
            
            # Convert results
            results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx == -1:  # No more results
                    break
                
                metadata = self.chunk_metadata.get(idx, {})
                if metadata:
                    result = SearchResult(
                        chunk_id=metadata['chunk_id'],
                        document_id=metadata['document_id'],
                        document_name=f"Document_{metadata['document_id'][:8]}",
                        content=metadata['content'],
                        score=float(score),
                        metadata=metadata.get('metadata', {})
                    )
                    results.append(result)
            
            logger.info(f"Vector search returned {len(results)} results for query: {query[:50]}...")
            return results
            
        except Exception as e:
            logger.error(f"Error in vector search: {str(e)}")
            return []
    
    async def get_embedding(self, text: str) -> List[float]:
        """Get embedding for a single text"""
        try:
            embedding = self.model.encode([text])
            return embedding[0].tolist()
        except Exception as e:
            logger.error(f"Error generating embedding: {str(e)}")
            return []
    
    async def _load_index(self):
        """Load existing FAISS index and metadata"""
        try:
            if self.index_path.exists() and self.metadata_path.exists():
                logger.info("Loading existing FAISS index")
                
                # Load index
                self.index = faiss.read_index(str(self.index_path))
                
                # Load metadata
                with open(self.metadata_path, 'rb') as f:
                    self.chunk_metadata = pickle.load(f)
                
                logger.info(f"Loaded index with {self.index.ntotal} vectors")
            else:
                logger.info("No existing index found, will create new one")
                
        except Exception as e:
            logger.error(f"Error loading index: {str(e)}")
            # Initialize empty index
            self.index = faiss.IndexFlatIP(self.dimension)
            self.chunk_metadata = {}
    
    async def _save_index(self):
        """Save FAISS index and metadata"""
        try:
            # Ensure directory exists
            self.index_path.parent.mkdir(parents=True, exist_ok=True)
            
            # Save index
            faiss.write_index(self.index, str(self.index_path))
            
            # Save metadata
            with open(self.metadata_path, 'wb') as f:
                pickle.dump(self.chunk_metadata, f)
            
            logger.info("Index and metadata saved successfully")
            
        except Exception as e:
            logger.error(f"Error saving index: {str(e)}")
            raise
    
    async def remove_document(self, document_id: str):
        """Remove all chunks of a document from the index"""
        try:
            # Find indices to remove
            indices_to_remove = []
            for idx, metadata in self.chunk_metadata.items():
                if metadata['document_id'] == document_id:
                    indices_to_remove.append(idx)
            
            if not indices_to_remove:
                logger.warning(f"No chunks found for document {document_id}")
                return
            
            # Remove from metadata
            for idx in indices_to_remove:
                del self.chunk_metadata[idx]
            
            # Note: FAISS doesn't support efficient removal of specific vectors
            # For production, consider using a different index or rebuilding periodically
            logger.warning("Document chunks removed from metadata, but FAISS index rebuild required for full removal")
            
        except Exception as e:
            logger.error(f"Error removing document from index: {str(e)}")
            raise
    
    async def get_stats(self) -> Dict[str, Any]:
        """Get statistics about the vector index"""
        return {
            "total_vectors": self.index.ntotal if self.index else 0,
            "dimension": self.dimension,
            "model_name": self.model_name,
            "index_size_mb": self.index_path.stat().st_size / (1024 * 1024) if self.index_path.exists() else 0
        }