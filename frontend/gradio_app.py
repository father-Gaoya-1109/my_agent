"""
Gradio frontend interface for RAG Document QA Platform
"""
import os
import json
import requests
import gradio as gr
import pandas as pd
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
from loguru import logger

from config import settings

class GradioInterface:
    """Gradio interface for the RAG Document QA Platform"""
    
    def __init__(self):
        self.api_base_url = f"http://{settings.HOST}:{settings.PORT}"
        self.session_history = []
        
    def upload_document(self, file) -> str:
        """Upload document to the backend"""
        try:
            if file is None:
                return "❌ Please select a file to upload."
            
            # Check file extension
            file_extension = os.path.splitext(file.name)[1].lower()
            if file_extension not in settings.SUPPORTED_FORMATS:
                return f"❌ Unsupported file format. Supported formats: {', '.join(settings.SUPPORTED_FORMATS)}"
            
            # Upload file
            with open(file.name, 'rb') as f:
                files = {'file': (os.path.basename(file.name), f, 'application/octet-stream')}
                response = requests.post(f"{self.api_base_url}/documents/upload", files=files)
            
            if response.status_code == 200:
                result = response.json()
                return f"✅ Document uploaded successfully!\n📄 File: {result['filename']}\n🆔 Document ID: {result['document_id']}\n📊 Status: {result['status']}\n💬 {result['message']}"
            else:
                error_detail = response.json().get('detail', 'Unknown error')
                return f"❌ Upload failed: {error_detail}"
                
        except Exception as e:
            logger.error(f"Error uploading document: {str(e)}")
            return f"❌ Error uploading document: {str(e)}"
    
    def get_documents(self) -> pd.DataFrame:
        """Get list of all documents"""
        try:
            response = requests.get(f"{self.api_base_url}/documents/")
            
            if response.status_code == 200:
                documents = response.json()
                
                if not documents:
                    return pd.DataFrame({"Message": ["No documents found"]})
                
                # Convert to DataFrame
                df_data = []
                for doc in documents:
                    df_data.append({
                        "Document ID": doc['id'][:8] + "...",
                        "Filename": doc['filename'],
                        "Type": doc['document_type'].upper(),
                        "Size (KB)": f"{doc['file_size'] / 1024:.1f}",
                        "Status": doc['status'].title(),
                        "Chunks": doc['chunk_count'],
                        "Upload Time": datetime.fromisoformat(doc['upload_time']).strftime("%Y-%m-%d %H:%M"),
                        "Processed": datetime.fromisoformat(doc['processed_time']).strftime("%Y-%m-%d %H:%M") if doc['processed_time'] else "N/A"
                    })
                
                return pd.DataFrame(df_data)
            else:
                return pd.DataFrame({"Error": [f"Failed to fetch documents: {response.status_code}"]})
                
        except Exception as e:
            logger.error(f"Error getting documents: {str(e)}")
            return pd.DataFrame({"Error": [f"Error: {str(e)}"]})
    
    def delete_document(self, document_id: str) -> str:
        """Delete a document"""
        try:
            if not document_id.strip():
                return "❌ Please enter a document ID."
            
            response = requests.delete(f"{self.api_base_url}/documents/{document_id}")
            
            if response.status_code == 200:
                return f"✅ Document {document_id} deleted successfully!"
            elif response.status_code == 404:
                return f"❌ Document {document_id} not found."
            else:
                error_detail = response.json().get('detail', 'Unknown error')
                return f"❌ Delete failed: {error_detail}"
                
        except Exception as e:
            logger.error(f"Error deleting document: {str(e)}")
            return f"❌ Error deleting document: {str(e)}"
    
    def simple_search(self, query: str, top_k: int = 5) -> Tuple[str, pd.DataFrame]:
        """Perform simple search"""
        try:
            if not query.strip():
                return "❌ Please enter a search query.", pd.DataFrame()
            
            payload = {
                "query": query,
                "top_k": top_k
            }
            
            response = requests.post(f"{self.api_base_url}/search/simple", json=payload)
            
            if response.status_code == 200:
                results = response.json()
                
                if not results:
                    return f"🔍 No results found for query: '{query}'", pd.DataFrame({"Message": ["No results found"]})
                
                # Create results DataFrame
                df_data = []
                for i, result in enumerate(results, 1):
                    df_data.append({
                        "Rank": i,
                        "Score": f"{result['score']:.4f}",
                        "Document": result['document_name'],
                        "Content Preview": result['content'][:200] + "..." if len(result['content']) > 200 else result['content'],
                        "Chunk ID": result['chunk_id'][:8] + "..."
                    })
                
                df = pd.DataFrame(df_data)
                summary = f"🔍 Found {len(results)} results for query: '{query}'"
                
                return summary, df
            else:
                error_detail = response.json().get('detail', 'Unknown error')
                return f"❌ Search failed: {error_detail}", pd.DataFrame()
                
        except Exception as e:
            logger.error(f"Error in simple search: {str(e)}")
            return f"❌ Error in search: {str(e)}", pd.DataFrame()
    
    def answer_question(self, question: str) -> Tuple[str, str, pd.DataFrame]:
        """Answer question using three-round retrieval"""
        try:
            if not question.strip():
                return "❌ Please enter a question.", "", pd.DataFrame()
            
            payload = {"question": question}
            
            response = requests.post(f"{self.api_base_url}/search/qa", json=payload)
            
            if response.status_code == 200:
                result = response.json()
                
                # Format answer
                answer = result['answer']
                confidence = result['confidence']
                processing_time = result['processing_time']
                
                # Create metadata
                metadata = f"""
📊 **Answer Confidence:** {confidence:.2%}
⏱️ **Processing Time:** {processing_time:.2f} seconds
🔄 **Retrieval Rounds:** {result['retrieval_rounds']}
📚 **Sources Used:** {len(result['sources'])}
"""
                
                # Create sources DataFrame
                sources_data = []
                for i, source in enumerate(result['sources'], 1):
                    sources_data.append({
                        "Rank": i,
                        "Score": f"{source['score']:.4f}",
                        "Document": source['document_name'],
                        "Content Preview": source['content'][:300] + "..." if len(source['content']) > 300 else source['content'],
                        "Final Rank": source['metadata'].get('final_rank', 'N/A'),
                        "Confidence Contribution": f"{source['metadata'].get('confidence_contribution', 0):.3f}"
                    })
                
                sources_df = pd.DataFrame(sources_data) if sources_data else pd.DataFrame({"Message": ["No sources available"]})
                
                # Add to session history
                self.session_history.append({
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                    "question": question,
                    "answer": answer,
                    "confidence": confidence
                })
                
                return answer, metadata, sources_df
            else:
                error_detail = response.json().get('detail', 'Unknown error')
                return f"❌ QA failed: {error_detail}", "", pd.DataFrame()
                
        except Exception as e:
            logger.error(f"Error in question answering: {str(e)}")
            return f"❌ Error in QA: {str(e)}", "", pd.DataFrame()
    
    def get_system_stats(self) -> str:
        """Get system statistics"""
        try:
            # Get document stats
            doc_response = requests.get(f"{self.api_base_url}/documents/stats/overview")
            search_response = requests.get(f"{self.api_base_url}/search/stats")
            
            stats_text = "## 📊 System Statistics\n\n"
            
            if doc_response.status_code == 200:
                doc_stats = doc_response.json()
                db_stats = doc_stats.get('database', {})
                
                stats_text += "### 📄 Document Statistics\n"
                stats_text += f"- **Total Documents:** {db_stats.get('total_documents', 0)}\n"
                stats_text += f"- **Total Chunks:** {db_stats.get('total_chunks', 0)}\n"
                stats_text += f"- **Total File Size:** {db_stats.get('total_file_size_mb', 0):.1f} MB\n"
                
                status_counts = db_stats.get('documents_by_status', {})
                if status_counts:
                    stats_text += "- **Documents by Status:**\n"
                    for status, count in status_counts.items():
                        stats_text += f"  - {status.title()}: {count}\n"
                
                stats_text += "\n"
            
            if search_response.status_code == 200:
                search_stats = search_response.json()
                retrieval_stats = search_stats.get('retrieval_system', {})
                
                stats_text += "### 🔍 Retrieval System Statistics\n"
                
                vector_stats = retrieval_stats.get('vector_search', {})
                if vector_stats:
                    stats_text += f"- **Vector Index Size:** {vector_stats.get('total_vectors', 0)} vectors\n"
                    stats_text += f"- **Embedding Model:** {vector_stats.get('model_name', 'N/A')}\n"
                    stats_text += f"- **Index Size:** {vector_stats.get('index_size_mb', 0):.1f} MB\n"
                
                bm25_stats = retrieval_stats.get('bm25_search', {})
                if bm25_stats:
                    stats_text += f"- **BM25 Vocabulary Size:** {bm25_stats.get('vocabulary_size', 0)}\n"
                    stats_text += f"- **BM25 Index Size:** {bm25_stats.get('index_size_mb', 0):.1f} MB\n"
                
                weights = retrieval_stats.get('weights', {})
                if weights:
                    stats_text += f"- **Vector Weight:** {weights.get('vector_weight', 0):.2f}\n"
                    stats_text += f"- **BM25 Weight:** {weights.get('bm25_weight', 0):.2f}\n"
            
            return stats_text
            
        except Exception as e:
            logger.error(f"Error getting system stats: {str(e)}")
            return f"❌ Error getting system stats: {str(e)}"
    
    def get_session_history(self) -> pd.DataFrame:
        """Get current session Q&A history"""
        if not self.session_history:
            return pd.DataFrame({"Message": ["No questions asked in this session"]})
        
        df_data = []
        for i, item in enumerate(reversed(self.session_history[-10:]), 1):  # Show last 10
            df_data.append({
                "Time": item['timestamp'],
                "Question": item['question'][:100] + "..." if len(item['question']) > 100 else item['question'],
                "Answer Preview": item['answer'][:150] + "..." if len(item['answer']) > 150 else item['answer'],
                "Confidence": f"{item['confidence']:.2%}"
            })
        
        return pd.DataFrame(df_data)
    
    def create_interface(self):
        """Create the Gradio interface"""
        
        # Custom CSS
        css = """
        .gradio-container {
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
        }
        .tab-nav button {
            font-size: 16px;
            font-weight: 500;
        }
        .markdown h1, .markdown h2, .markdown h3 {
            color: #2563eb;
        }
        """
        
        with gr.Blocks(css=css, title="RAG Document QA Platform", theme=gr.themes.Soft()) as interface:
            
            gr.Markdown("""
            # 🤖 RAG Document QA Platform
            
            **Enterprise multi-source document intelligent Q&A system** powered by hybrid retrieval and three-round optimization mechanism.
            
            Upload documents, ask questions, and get intelligent answers with source citations!
            """)
            
            with gr.Tabs():
                
                # Document Management Tab
                with gr.Tab("📄 Document Management"):
                    gr.Markdown("### Upload and manage your documents")
                    
                    with gr.Row():
                        with gr.Column(scale=2):
                            file_input = gr.File(
                                label="Select Document",
                                file_types=[".pdf", ".docx", ".csv", ".txt", ".xlsx"],
                                type="filepath"
                            )
                            upload_btn = gr.Button("📤 Upload Document", variant="primary")
                            upload_output = gr.Textbox(label="Upload Status", lines=3)
                        
                        with gr.Column(scale=1):
                            gr.Markdown("""
                            **Supported Formats:**
                            - 📄 PDF files
                            - 📝 Word documents (.docx)
                            - 📊 CSV files
                            - 📋 Text files (.txt)
                            - 📈 Excel files (.xlsx)
                            
                            **Max file size:** 50MB
                            """)
                    
                    gr.Markdown("### Document Library")
                    
                    with gr.Row():
                        refresh_btn = gr.Button("🔄 Refresh List")
                        delete_id_input = gr.Textbox(label="Document ID to Delete", placeholder="Enter document ID...")
                        delete_btn = gr.Button("🗑️ Delete Document", variant="stop")
                    
                    documents_table = gr.Dataframe(
                        label="Documents",
                        interactive=False,
                        wrap=True
                    )
                    delete_output = gr.Textbox(label="Delete Status")
                
                # Question Answering Tab
                with gr.Tab("🤔 Question Answering"):
                    gr.Markdown("### Ask questions about your documents")
                    
                    with gr.Row():
                        with gr.Column(scale=3):
                            question_input = gr.Textbox(
                                label="Your Question",
                                placeholder="Ask anything about your uploaded documents...",
                                lines=2
                            )
                            qa_btn = gr.Button("🔍 Get Answer", variant="primary", size="lg")
                        
                        with gr.Column(scale=1):
                            gr.Markdown("""
                            **Tips for better results:**
                            - Be specific in your questions
                            - Use keywords from your documents
                            - Ask one question at a time
                            - Questions can be in Chinese or English
                            """)
                    
                    answer_output = gr.Textbox(
                        label="Answer",
                        lines=8,
                        show_copy_button=True
                    )
                    
                    metadata_output = gr.Markdown(label="Answer Metadata")
                    
                    sources_table = gr.Dataframe(
                        label="Source Documents",
                        interactive=False,
                        wrap=True
                    )
                
                # Simple Search Tab
                with gr.Tab("🔍 Simple Search"):
                    gr.Markdown("### Search through document content")
                    
                    with gr.Row():
                        search_input = gr.Textbox(
                            label="Search Query",
                            placeholder="Enter keywords to search...",
                            scale=3
                        )
                        top_k_input = gr.Slider(
                            label="Number of Results",
                            minimum=1,
                            maximum=20,
                            value=5,
                            step=1,
                            scale=1
                        )
                    
                    search_btn = gr.Button("🔍 Search", variant="primary")
                    search_summary = gr.Textbox(label="Search Summary")
                    search_results = gr.Dataframe(
                        label="Search Results",
                        interactive=False,
                        wrap=True
                    )
                
                # System Status Tab
                with gr.Tab("📊 System Status"):
                    gr.Markdown("### System statistics and session history")
                    
                    with gr.Row():
                        stats_btn = gr.Button("📊 Refresh Stats", variant="secondary")
                        history_btn = gr.Button("📝 Refresh History", variant="secondary")
                    
                    system_stats = gr.Markdown(label="System Statistics")
                    session_history = gr.Dataframe(
                        label="Recent Q&A History",
                        interactive=False,
                        wrap=True
                    )
            
            # Event handlers
            upload_btn.click(
                fn=self.upload_document,
                inputs=[file_input],
                outputs=[upload_output]
            )
            
            refresh_btn.click(
                fn=self.get_documents,
                outputs=[documents_table]
            )
            
            delete_btn.click(
                fn=self.delete_document,
                inputs=[delete_id_input],
                outputs=[delete_output]
            )
            
            qa_btn.click(
                fn=self.answer_question,
                inputs=[question_input],
                outputs=[answer_output, metadata_output, sources_table]
            )
            
            search_btn.click(
                fn=self.simple_search,
                inputs=[search_input, top_k_input],
                outputs=[search_summary, search_results]
            )
            
            stats_btn.click(
                fn=self.get_system_stats,
                outputs=[system_stats]
            )
            
            history_btn.click(
                fn=self.get_session_history,
                outputs=[session_history]
            )
            
            # Load initial data
            interface.load(
                fn=self.get_documents,
                outputs=[documents_table]
            )
            
            interface.load(
                fn=self.get_system_stats,
                outputs=[system_stats]
            )
        
        return interface

def main():
    """Main function to run Gradio interface"""
    try:
        logger.info("Starting Gradio interface...")
        
        # Create interface
        gradio_interface = GradioInterface()
        interface = gradio_interface.create_interface()
        
        # Launch interface
        interface.launch(
            server_name=settings.HOST,
            server_port=settings.GRADIO_PORT,
            share=False,
            show_error=True,
            show_tips=True,
            enable_queue=True
        )
        
    except Exception as e:
        logger.error(f"Error starting Gradio interface: {str(e)}")
        raise

if __name__ == "__main__":
    main()