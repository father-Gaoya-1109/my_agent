# 🤖 RAG Document QA Platform

**Enterprise multi-source document intelligent Q&A system** powered by hybrid retrieval and three-round optimization mechanism.

## ✨ Features

- 📄 **Multi-format Document Support**: PDF, DOCX, CSV, TXT, XLSX
- 🔍 **Hybrid Retrieval**: Combines FAISS vector search and BM25 keyword matching
- 🤖 **Three-Round Retrieval**: LLM-guided optimization for better recall and consistency
- 🎯 **Cross-Encoder Reranking**: Improved relevance scoring
- 🌐 **RESTful API**: FastAPI backend with comprehensive endpoints
- 🎨 **User-Friendly Interface**: Gradio-based web interface
- 🐳 **Easy Deployment**: Docker support for local and cloud deployment
- 📊 **Real-time Analytics**: System statistics and performance monitoring

## 🏗️ Architecture

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Gradio UI     │    │   FastAPI       │    │   Ollama LLM    │
│   (Frontend)    │◄──►│   (Backend)     │◄──►│   (Models)      │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                              │
                              ▼
                    ┌─────────────────┐
                    │  Hybrid Search  │
                    │                 │
                    │  ┌───────────┐  │
                    │  │   FAISS   │  │
                    │  │  Vector   │  │
                    │  │  Search   │  │
                    │  └───────────┘  │
                    │                 │
                    │  ┌───────────┐  │
                    │  │   BM25    │  │
                    │  │ Keyword   │  │
                    │  │  Search   │  │
                    │  └───────────┘  │
                    └─────────────────┘
                              │
                              ▼
                    ┌─────────────────┐
                    │ Three-Round     │
                    │ Retrieval       │
                    │                 │
                    │ Round 1: Query  │
                    │ Expansion       │
                    │                 │
                    │ Round 2: LLM    │
                    │ Reranking       │
                    │                 │
                    │ Round 3: Answer │
                    │ Generation      │
                    └─────────────────┘
```

## 🚀 Quick Start

### Option 1: Docker Deployment (Recommended)

1. **Prerequisites**
   ```bash
   # Install Docker and Docker Compose
   # https://docs.docker.com/get-docker/
   ```

2. **Clone and Start**
   ```bash
   git clone <repository-url>
   cd my_agent
   ./scripts/start_docker.sh
   ```

3. **Access the Platform**
   - Frontend: http://localhost:12001
   - Backend API: http://localhost:12000
   - API Docs: http://localhost:12000/docs

### Option 2: Local Development

1. **Prerequisites**
   ```bash
   # Install Python 3.8+
   # Install Ollama: https://ollama.ai
   
   # Start Ollama service
   ollama serve
   
   # Pull a model (e.g., llama2)
   ollama pull llama2
   ```

2. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Start Services**
   ```bash
   ./scripts/start_local.sh
   ```

## 📖 Usage Guide

### 1. Document Upload

- Support formats: PDF, DOCX, CSV, TXT, XLSX
- Maximum file size: 50MB
- Automatic text extraction and chunking
- Real-time processing status

### 2. Question Answering

- **Three-Round Retrieval Process**:
  1. **Round 1**: Query expansion and initial retrieval
  2. **Round 2**: LLM-guided reranking and filtering
  3. **Round 3**: Final answer generation with confidence scoring

- **Features**:
  - Source citation with relevance scores
  - Confidence assessment
  - Processing time tracking
  - Multi-language support (Chinese/English)

### 3. Simple Search

- Direct document content search
- Hybrid scoring (Vector + BM25)
- Configurable result count
- Content preview with highlighting

### 4. System Management

- Document library management
- Real-time system statistics
- Performance monitoring
- Configuration tuning

## 🔧 Configuration

### Environment Variables

Create a `.env` file based on `.env.example`:

```bash
# Application Configuration
DEBUG=true
HOST=0.0.0.0
PORT=12000
GRADIO_PORT=12001

# Ollama Configuration
OLLAMA_BASE_URL=http://localhost:11434
DEFAULT_MODEL=llama2

# Model Configuration
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
CROSS_ENCODER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2

# Retrieval Configuration
TOP_K_RETRIEVAL=20
TOP_K_RERANK=5
BM25_WEIGHT=0.3
VECTOR_WEIGHT=0.7
```

### Advanced Configuration

- **Hybrid Search Weights**: Adjust vector vs. BM25 importance
- **Three-Round Parameters**: Configure retrieval rounds (K values)
- **Model Selection**: Choose different embedding and LLM models
- **Chunk Settings**: Customize document chunking parameters

## 📊 API Documentation

### Document Management

- `POST /documents/upload` - Upload document
- `GET /documents/` - List all documents
- `GET /documents/{id}` - Get document details
- `DELETE /documents/{id}` - Delete document
- `GET /documents/{id}/chunks` - Get document chunks

### Search & QA

- `POST /search/simple` - Simple hybrid search
- `POST /search/qa` - Question answering with three-round retrieval
- `GET /search/stats` - Search system statistics
- `POST /search/config/weights` - Update hybrid weights
- `POST /search/config/rounds` - Update round configuration

### System

- `GET /health` - Health check
- `GET /` - API information

## 🧪 Testing

```bash
# Run unit tests
python -m pytest tests/unit/

# Run integration tests
python -m pytest tests/integration/

# Run all tests
python -m pytest
```

## 📈 Performance Optimization

### Recommended Hardware

- **CPU**: 4+ cores
- **RAM**: 8GB+ (16GB recommended)
- **Storage**: SSD recommended for index performance
- **GPU**: Optional, for faster embedding generation

### Optimization Tips

1. **Index Optimization**
   - Use appropriate FAISS index type for your data size
   - Regular index rebuilding for optimal performance
   - Consider GPU acceleration for large datasets

2. **Model Selection**
   - Choose appropriate embedding model size vs. accuracy trade-off
   - Use quantized models for faster inference
   - Consider local vs. cloud model deployment

3. **Caching**
   - Enable embedding caching for repeated queries
   - Implement query result caching
   - Use persistent storage for indexes

## 🔒 Security Considerations

- Input validation for all file uploads
- Rate limiting for API endpoints
- Secure file storage and access
- Environment variable protection
- Regular security updates

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🆘 Support

- **Documentation**: Check this README and API docs
- **Issues**: Create GitHub issues for bugs and feature requests
- **Discussions**: Use GitHub discussions for questions

## 🔄 Changelog

### v1.0.0
- Initial release
- Multi-format document support
- Hybrid retrieval system
- Three-round retrieval mechanism
- Gradio web interface
- Docker deployment support

## 🙏 Acknowledgments

- [FastAPI](https://fastapi.tiangolo.com/) - Modern web framework
- [Gradio](https://gradio.app/) - ML web interfaces
- [FAISS](https://faiss.ai/) - Vector similarity search
- [Sentence Transformers](https://www.sbert.net/) - Embedding models
- [Ollama](https://ollama.ai/) - Local LLM deployment
- [BM25](https://en.wikipedia.org/wiki/Okapi_BM25) - Keyword search algorithm
