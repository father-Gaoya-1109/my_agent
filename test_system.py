#!/usr/bin/env python3
"""
Simple system test to verify the RAG Document QA Platform
"""
import asyncio
import sys
import os
from pathlib import Path

# Add the project root to Python path
sys.path.insert(0, str(Path(__file__).parent))

from backend.core import DatabaseManager
from backend.services import DocumentProcessor, ThreeRoundRetrievalService
from config import settings

async def test_system():
    """Test basic system functionality"""
    print("🧪 Testing RAG Document QA Platform...")
    
    try:
        # Test 1: Database initialization
        print("\n1️⃣ Testing database initialization...")
        db_manager = DatabaseManager()
        stats = db_manager.get_stats()
        print(f"✅ Database initialized. Stats: {stats}")
        
        # Test 2: Document processor
        print("\n2️⃣ Testing document processor...")
        processor = DocumentProcessor()
        print("✅ Document processor initialized")
        
        # Test 3: Retrieval service initialization
        print("\n3️⃣ Testing retrieval service...")
        retrieval_service = ThreeRoundRetrievalService()
        
        # This will fail if Ollama is not running, but we'll catch it
        try:
            await retrieval_service.initialize()
            print("✅ Retrieval service initialized successfully")
            
            # Test 4: Simple search (should work even with empty index)
            print("\n4️⃣ Testing simple search...")
            results = await retrieval_service.simple_search("test query", top_k=5)
            print(f"✅ Simple search completed. Found {len(results)} results")
            
        except Exception as e:
            print(f"⚠️  Retrieval service initialization failed: {str(e)}")
            print("   This is expected if Ollama is not running")
        
        # Test 5: Configuration
        print("\n5️⃣ Testing configuration...")
        print(f"✅ App name: {settings.APP_NAME}")
        print(f"✅ Host: {settings.HOST}:{settings.PORT}")
        print(f"✅ Data directory: {settings.DATA_DIR}")
        print(f"✅ Supported formats: {settings.SUPPORTED_FORMATS}")
        
        print("\n🎉 System test completed successfully!")
        print("\n📋 Next steps:")
        print("   1. Install and start Ollama: https://ollama.ai")
        print("   2. Pull a model: ollama pull llama2")
        print("   3. Start the system: ./scripts/start_local.sh")
        
        return True
        
    except Exception as e:
        print(f"\n❌ System test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main test function"""
    success = asyncio.run(test_system())
    sys.exit(0 if success else 1)

if __name__ == "__main__":
    main()