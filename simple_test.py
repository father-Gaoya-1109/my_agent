#!/usr/bin/env python3
"""
Simple test to verify basic system components
"""
import sys
import os
from pathlib import Path

# Add the project root to Python path
sys.path.insert(0, str(Path(__file__).parent))

def test_imports():
    """Test basic imports"""
    print("🧪 Testing basic imports...")
    
    try:
        # Test config
        from config import settings
        print(f"✅ Config loaded: {settings.APP_NAME}")
        
        # Test database
        from backend.core import DatabaseManager
        db = DatabaseManager()
        print("✅ Database manager initialized")
        
        # Test basic document processing
        from backend.services.document_processor import DocumentProcessor
        processor = DocumentProcessor()
        print("✅ Document processor initialized")
        
        print("\n🎉 Basic system components are working!")
        return True
        
    except Exception as e:
        print(f"❌ Import test failed: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def test_directories():
    """Test directory structure"""
    print("\n📁 Testing directory structure...")
    
    required_dirs = [
        "backend",
        "frontend", 
        "config",
        "data",
        "scripts"
    ]
    
    for dir_name in required_dirs:
        if os.path.exists(dir_name):
            print(f"✅ {dir_name}/ exists")
        else:
            print(f"❌ {dir_name}/ missing")
            return False
    
    print("✅ Directory structure is correct")
    return True

def test_files():
    """Test key files"""
    print("\n📄 Testing key files...")
    
    required_files = [
        "main.py",
        "requirements.txt",
        "README.md",
        "docker-compose.yml",
        "config/settings.py",
        "backend/core/database.py",
        "frontend/gradio_app.py"
    ]
    
    for file_name in required_files:
        if os.path.exists(file_name):
            print(f"✅ {file_name} exists")
        else:
            print(f"❌ {file_name} missing")
            return False
    
    print("✅ All key files are present")
    return True

def main():
    """Main test function"""
    print("🚀 RAG Document QA Platform - Simple System Test")
    print("=" * 50)
    
    tests = [
        test_directories,
        test_files,
        test_imports
    ]
    
    all_passed = True
    for test in tests:
        if not test():
            all_passed = False
    
    print("\n" + "=" * 50)
    if all_passed:
        print("🎉 All tests passed! System is ready.")
        print("\n📋 Next steps:")
        print("   1. Install dependencies: pip install -r requirements.txt")
        print("   2. Install and start Ollama: https://ollama.ai")
        print("   3. Start the system: ./scripts/start_local.sh")
    else:
        print("❌ Some tests failed. Please check the errors above.")
    
    return all_passed

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)