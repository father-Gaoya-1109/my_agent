"""
LLM service for interacting with Ollama models
"""
import json
import asyncio
from typing import List, Dict, Any, Optional
import requests
from loguru import logger

from config import settings

class LLMService:
    """Handles interactions with Ollama LLM models"""
    
    def __init__(self):
        self.base_url = settings.OLLAMA_BASE_URL
        self.default_model = settings.DEFAULT_MODEL
        self.max_tokens = settings.MAX_TOKENS
        self.temperature = settings.TEMPERATURE
        
    async def initialize(self):
        """Initialize LLM service and check model availability"""
        try:
            # Check if Ollama is running
            response = requests.get(f"{self.base_url}/api/tags", timeout=10)
            if response.status_code == 200:
                models = response.json().get('models', [])
                model_names = [model['name'] for model in models]
                
                if self.default_model not in model_names:
                    logger.warning(f"Default model {self.default_model} not found. Available models: {model_names}")
                    if model_names:
                        self.default_model = model_names[0]
                        logger.info(f"Using model: {self.default_model}")
                
                logger.info(f"LLM service initialized with model: {self.default_model}")
            else:
                logger.error(f"Failed to connect to Ollama at {self.base_url}")
                raise ConnectionError("Ollama service not available")
                
        except Exception as e:
            logger.error(f"Error initializing LLM service: {str(e)}")
            raise
    
    async def generate_response(self, prompt: str, model: str = None, 
                              temperature: float = None, max_tokens: int = None) -> str:
        """Generate response from LLM"""
        try:
            model = model or self.default_model
            temperature = temperature or self.temperature
            max_tokens = max_tokens or self.max_tokens
            
            payload = {
                "model": model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": max_tokens
                }
            }
            
            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=60
            )
            
            if response.status_code == 200:
                result = response.json()
                return result.get('response', '').strip()
            else:
                logger.error(f"LLM generation failed: {response.status_code} - {response.text}")
                return ""
                
        except Exception as e:
            logger.error(f"Error generating LLM response: {str(e)}")
            return ""
    
    async def generate_query_expansion(self, original_query: str) -> List[str]:
        """Generate expanded queries for better retrieval"""
        try:
            prompt = f"""
Given the following user question, generate 3 alternative ways to ask the same question that might help find relevant information in a document database. Focus on different keywords and phrasings.

Original question: {original_query}

Please provide 3 alternative questions, one per line:
1.
2.
3.
"""
            
            response = await self.generate_response(prompt, temperature=0.3)
            
            # Parse the response to extract alternative queries
            expanded_queries = []
            lines = response.split('\n')
            
            for line in lines:
                line = line.strip()
                if line and (line.startswith('1.') or line.startswith('2.') or line.startswith('3.')):
                    query = line[2:].strip()
                    if query and query != original_query:
                        expanded_queries.append(query)
            
            # Add original query
            expanded_queries.insert(0, original_query)
            
            logger.info(f"Generated {len(expanded_queries)} expanded queries")
            return expanded_queries[:4]  # Limit to 4 queries total
            
        except Exception as e:
            logger.error(f"Error generating query expansion: {str(e)}")
            return [original_query]
    
    async def rerank_passages(self, query: str, passages: List[str]) -> List[int]:
        """Use LLM to rerank passages based on relevance to query"""
        try:
            if not passages:
                return []
            
            # Create numbered passages
            numbered_passages = []
            for i, passage in enumerate(passages):
                numbered_passages.append(f"{i+1}. {passage[:200]}...")
            
            passages_text = "\n\n".join(numbered_passages)
            
            prompt = f"""
Given the following question and a list of text passages, rank the passages by their relevance to answering the question. Return only the numbers of the passages in order of relevance (most relevant first).

Question: {query}

Passages:
{passages_text}

Please rank the passages by relevance (most relevant first). Return only the numbers separated by commas:
"""
            
            response = await self.generate_response(prompt, temperature=0.1)
            
            # Parse the ranking
            try:
                # Extract numbers from response
                import re
                numbers = re.findall(r'\d+', response)
                ranking = [int(num) - 1 for num in numbers if 1 <= int(num) <= len(passages)]
                
                # Add any missing indices
                for i in range(len(passages)):
                    if i not in ranking:
                        ranking.append(i)
                
                return ranking[:len(passages)]
                
            except:
                # Fallback to original order
                return list(range(len(passages)))
                
        except Exception as e:
            logger.error(f"Error reranking passages: {str(e)}")
            return list(range(len(passages)))
    
    async def generate_answer(self, question: str, context_passages: List[str]) -> str:
        """Generate answer based on question and context passages"""
        try:
            # Combine context passages
            context = "\n\n".join([f"Passage {i+1}: {passage}" for i, passage in enumerate(context_passages)])
            
            prompt = f"""
Based on the following context passages, please answer the user's question. If the answer cannot be found in the provided context, please say so clearly.

Context:
{context}

Question: {question}

Please provide a comprehensive answer based on the context above:
"""
            
            answer = await self.generate_response(prompt, temperature=0.2)
            
            if not answer:
                return "I apologize, but I couldn't generate an answer based on the provided context."
            
            return answer
            
        except Exception as e:
            logger.error(f"Error generating answer: {str(e)}")
            return "I apologize, but there was an error generating the answer."
    
    async def extract_keywords(self, text: str) -> List[str]:
        """Extract key terms from text for better retrieval"""
        try:
            prompt = f"""
Extract the most important keywords and key phrases from the following text. Focus on nouns, technical terms, and important concepts. Return them as a comma-separated list.

Text: {text[:500]}...

Keywords:
"""
            
            response = await self.generate_response(prompt, temperature=0.1)
            
            # Parse keywords
            keywords = []
            if response:
                # Split by comma and clean up
                raw_keywords = response.split(',')
                for keyword in raw_keywords:
                    keyword = keyword.strip().strip('"').strip("'")
                    if keyword and len(keyword) > 1:
                        keywords.append(keyword)
            
            return keywords[:10]  # Limit to top 10 keywords
            
        except Exception as e:
            logger.error(f"Error extracting keywords: {str(e)}")
            return []
    
    async def assess_answer_quality(self, question: str, answer: str, context: str) -> float:
        """Assess the quality of generated answer"""
        try:
            prompt = f"""
Evaluate the quality of the following answer to the given question based on the provided context. Rate the answer on a scale of 0.0 to 1.0 where:
- 1.0 = Perfect answer, fully addresses the question with accurate information from context
- 0.8 = Good answer, mostly addresses the question with minor gaps
- 0.6 = Adequate answer, partially addresses the question
- 0.4 = Poor answer, barely addresses the question
- 0.2 = Very poor answer, mostly irrelevant
- 0.0 = No answer or completely wrong

Question: {question}

Context: {context[:500]}...

Answer: {answer}

Please provide only a numerical score between 0.0 and 1.0:
"""
            
            response = await self.generate_response(prompt, temperature=0.1)
            
            # Extract numerical score
            try:
                import re
                score_match = re.search(r'(\d+\.?\d*)', response)
                if score_match:
                    score = float(score_match.group(1))
                    return min(max(score, 0.0), 1.0)  # Clamp between 0 and 1
            except:
                pass
            
            return 0.5  # Default score if parsing fails
            
        except Exception as e:
            logger.error(f"Error assessing answer quality: {str(e)}")
            return 0.5
    
    async def get_available_models(self) -> List[str]:
        """Get list of available models"""
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=10)
            if response.status_code == 200:
                models = response.json().get('models', [])
                return [model['name'] for model in models]
            return []
        except Exception as e:
            logger.error(f"Error getting available models: {str(e)}")
            return []