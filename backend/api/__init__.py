from .document_routes import router as document_router
from .search_routes import router as search_router

__all__ = ["document_router", "search_router"]