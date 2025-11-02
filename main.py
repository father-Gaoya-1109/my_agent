"""
Main FastAPI application
"""
import asyncio
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from loguru import logger
import uvicorn

from config import settings
from backend.core import DatabaseManager
from backend.services import DocumentProcessor, ThreeRoundRetrievalService
from backend.api import document_router, search_router
from backend.api.document_routes import init_services as init_document_services
from backend.api.search_routes import init_service as init_search_service

# Global services
db_manager = None
document_processor = None
retrieval_service = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan management"""
    global db_manager, document_processor, retrieval_service
    
    try:
        logger.info("Initializing RAG Document QA Platform...")
        
        # Initialize database
        db_manager = DatabaseManager()
        logger.info("Database initialized")
        
        # Initialize document processor
        document_processor = DocumentProcessor()
        logger.info("Document processor initialized")
        
        # Initialize retrieval service
        retrieval_service = ThreeRoundRetrievalService()
        await retrieval_service.initialize()
        logger.info("Retrieval service initialized")
        
        # Initialize API route services
        init_document_services(db_manager, document_processor, retrieval_service)
        init_search_service(retrieval_service)
        
        logger.info("All services initialized successfully")
        
        yield
        
    except Exception as e:
        logger.error(f"Error during startup: {str(e)}")
        raise
    finally:
        logger.info("Shutting down services...")

# Create FastAPI app
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="Enterprise multi-source document RAG architecture intelligent Q&A platform",
    lifespan=lifespan
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(document_router)
app.include_router(search_router)

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "Welcome to RAG Document QA Platform",
        "version": settings.APP_VERSION,
        "docs": "/docs"
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        # Check database
        db_stats = db_manager.get_stats() if db_manager else {}
        
        # Check retrieval service
        retrieval_stats = await retrieval_service.get_stats() if retrieval_service else {}
        
        return {
            "status": "healthy",
            "database": "connected" if db_stats else "disconnected",
            "retrieval_service": "ready" if retrieval_stats else "not ready",
            "stats": {
                "database": db_stats,
                "retrieval": retrieval_stats
            }
        }
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return {
            "status": "unhealthy",
            "error": str(e)
        }

if __name__ == "__main__":
    logger.info(f"Starting {settings.APP_NAME} on {settings.HOST}:{settings.PORT}")
    
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level="info"
    )