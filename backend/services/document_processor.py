"""
Document processing service for handling various file formats
"""
import os
import uuid
import hashlib
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime

import PyPDF2
import pandas as pd
from docx import Document as DocxDocument
import jieba
import re
from loguru import logger

from backend.models import Document, DocumentChunk, DocumentType, DocumentStatus
from config import settings

class DocumentProcessor:
    """Handles document parsing and text extraction"""
    
    def __init__(self):
        self.supported_formats = {
            '.pdf': self._process_pdf,
            '.docx': self._process_docx,
            '.csv': self._process_csv,
            '.txt': self._process_txt,
            '.xlsx': self._process_excel
        }
    
    async def process_document(self, file_path: str, original_filename: str) -> Document:
        """Process a document and extract text chunks"""
        try:
            file_path = Path(file_path)
            file_extension = file_path.suffix.lower()
            
            if file_extension not in self.supported_formats:
                raise ValueError(f"Unsupported file format: {file_extension}")
            
            # Create document record
            document_id = str(uuid.uuid4())
            document = Document(
                id=document_id,
                filename=file_path.name,
                original_filename=original_filename,
                file_path=str(file_path),
                file_size=file_path.stat().st_size,
                document_type=DocumentType(file_extension[1:]),
                status=DocumentStatus.PROCESSING,
                upload_time=datetime.now()
            )
            
            # Extract text content
            processor = self.supported_formats[file_extension]
            text_content = await processor(file_path)
            
            # Create text chunks
            chunks = self._create_chunks(text_content, document_id)
            
            # Update document status
            document.status = DocumentStatus.PROCESSED
            document.processed_time = datetime.now()
            document.chunk_count = len(chunks)
            
            logger.info(f"Processed document {original_filename}: {len(chunks)} chunks created")
            
            return document, chunks
            
        except Exception as e:
            logger.error(f"Error processing document {original_filename}: {str(e)}")
            document.status = DocumentStatus.FAILED
            raise
    
    async def _process_pdf(self, file_path: Path) -> str:
        """Extract text from PDF file"""
        text_content = []
        
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                for page_num, page in enumerate(pdf_reader.pages):
                    try:
                        text = page.extract_text()
                        if text.strip():
                            text_content.append(f"[Page {page_num + 1}]\n{text}")
                    except Exception as e:
                        logger.warning(f"Error extracting text from page {page_num + 1}: {str(e)}")
                        continue
                        
        except Exception as e:
            logger.error(f"Error reading PDF file {file_path}: {str(e)}")
            raise
        
        return "\n\n".join(text_content)
    
    async def _process_docx(self, file_path: Path) -> str:
        """Extract text from DOCX file"""
        try:
            doc = DocxDocument(file_path)
            text_content = []
            
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    text_content.append(paragraph.text)
            
            # Extract text from tables
            for table in doc.tables:
                for row in table.rows:
                    row_text = []
                    for cell in row.cells:
                        if cell.text.strip():
                            row_text.append(cell.text.strip())
                    if row_text:
                        text_content.append(" | ".join(row_text))
            
            return "\n\n".join(text_content)
            
        except Exception as e:
            logger.error(f"Error reading DOCX file {file_path}: {str(e)}")
            raise
    
    async def _process_csv(self, file_path: Path) -> str:
        """Extract text from CSV file"""
        try:
            # Try different encodings
            encodings = ['utf-8', 'gbk', 'gb2312', 'latin-1']
            df = None
            
            for encoding in encodings:
                try:
                    df = pd.read_csv(file_path, encoding=encoding)
                    break
                except UnicodeDecodeError:
                    continue
            
            if df is None:
                raise ValueError("Could not decode CSV file with any supported encoding")
            
            # Convert DataFrame to text
            text_content = []
            
            # Add column headers
            headers = " | ".join(df.columns.astype(str))
            text_content.append(f"Headers: {headers}")
            
            # Add rows
            for index, row in df.iterrows():
                row_text = " | ".join(row.astype(str))
                text_content.append(f"Row {index + 1}: {row_text}")
            
            return "\n".join(text_content)
            
        except Exception as e:
            logger.error(f"Error reading CSV file {file_path}: {str(e)}")
            raise
    
    async def _process_txt(self, file_path: Path) -> str:
        """Extract text from TXT file"""
        try:
            # Try different encodings
            encodings = ['utf-8', 'gbk', 'gb2312', 'latin-1']
            
            for encoding in encodings:
                try:
                    with open(file_path, 'r', encoding=encoding) as file:
                        return file.read()
                except UnicodeDecodeError:
                    continue
            
            raise ValueError("Could not decode text file with any supported encoding")
            
        except Exception as e:
            logger.error(f"Error reading TXT file {file_path}: {str(e)}")
            raise
    
    async def _process_excel(self, file_path: Path) -> str:
        """Extract text from Excel file"""
        try:
            # Read all sheets
            excel_file = pd.ExcelFile(file_path)
            text_content = []
            
            for sheet_name in excel_file.sheet_names:
                df = pd.read_excel(file_path, sheet_name=sheet_name)
                
                text_content.append(f"[Sheet: {sheet_name}]")
                
                # Add column headers
                headers = " | ".join(df.columns.astype(str))
                text_content.append(f"Headers: {headers}")
                
                # Add rows
                for index, row in df.iterrows():
                    row_text = " | ".join(row.astype(str))
                    text_content.append(f"Row {index + 1}: {row_text}")
                
                text_content.append("")  # Add blank line between sheets
            
            return "\n".join(text_content)
            
        except Exception as e:
            logger.error(f"Error reading Excel file {file_path}: {str(e)}")
            raise
    
    def _create_chunks(self, text: str, document_id: str) -> List[DocumentChunk]:
        """Split text into chunks for processing"""
        chunks = []
        
        # Clean and preprocess text
        text = self._clean_text(text)
        
        # Split into sentences for better chunking
        sentences = self._split_sentences(text)
        
        current_chunk = ""
        current_start = 0
        chunk_index = 0
        
        for sentence in sentences:
            # Check if adding this sentence would exceed chunk size
            if len(current_chunk) + len(sentence) > settings.CHUNK_SIZE:
                if current_chunk.strip():
                    # Create chunk
                    chunk = DocumentChunk(
                        id=str(uuid.uuid4()),
                        document_id=document_id,
                        content=current_chunk.strip(),
                        chunk_index=chunk_index,
                        start_char=current_start,
                        end_char=current_start + len(current_chunk),
                        metadata={"sentence_count": len(current_chunk.split('。'))}
                    )
                    chunks.append(chunk)
                    chunk_index += 1
                
                # Start new chunk with overlap
                overlap_text = self._get_overlap_text(current_chunk, settings.CHUNK_OVERLAP)
                current_chunk = overlap_text + sentence
                current_start += len(current_chunk) - len(overlap_text)
            else:
                current_chunk += sentence
        
        # Add final chunk
        if current_chunk.strip():
            chunk = DocumentChunk(
                id=str(uuid.uuid4()),
                document_id=document_id,
                content=current_chunk.strip(),
                chunk_index=chunk_index,
                start_char=current_start,
                end_char=current_start + len(current_chunk),
                metadata={"sentence_count": len(current_chunk.split('。'))}
            )
            chunks.append(chunk)
        
        return chunks
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text"""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep Chinese punctuation
        text = re.sub(r'[^\w\s\u4e00-\u9fff。，！？；：""''（）【】《》]', ' ', text)
        
        # Normalize whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences"""
        # Split by Chinese and English sentence endings
        sentences = re.split(r'[。！？.!?]+', text)
        
        # Filter out empty sentences and add punctuation back
        result = []
        for i, sentence in enumerate(sentences):
            sentence = sentence.strip()
            if sentence:
                # Add appropriate punctuation
                if i < len(sentences) - 1:
                    if any(char in sentence for char in '。！？'):
                        result.append(sentence)
                    else:
                        result.append(sentence + '。')
                else:
                    result.append(sentence)
        
        return result
    
    def _get_overlap_text(self, text: str, overlap_size: int) -> str:
        """Get overlap text from the end of current chunk"""
        if len(text) <= overlap_size:
            return text
        
        # Try to find a good breaking point (sentence boundary)
        overlap_text = text[-overlap_size:]
        
        # Find the last sentence boundary
        for punct in ['。', '！', '？', '.', '!', '?']:
            last_punct = overlap_text.rfind(punct)
            if last_punct > overlap_size // 2:
                return overlap_text[last_punct + 1:].strip()
        
        return overlap_text