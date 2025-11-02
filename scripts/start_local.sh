#!/bin/bash

# Start RAG Document QA Platform locally

echo "🚀 Starting RAG Document QA Platform..."

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Python 3 is not installed. Please install Python 3.8 or higher."
    exit 1
fi

# Check if pip is installed
if ! command -v pip &> /dev/null; then
    echo "❌ pip is not installed. Please install pip."
    exit 1
fi

# Install dependencies
echo "📦 Installing dependencies..."
pip install -r requirements.txt

# Check if Ollama is running
echo "🔍 Checking Ollama service..."
if ! curl -s http://localhost:11434/api/tags > /dev/null; then
    echo "⚠️  Ollama is not running. Please start Ollama first:"
    echo "   1. Install Ollama from https://ollama.ai"
    echo "   2. Run: ollama serve"
    echo "   3. Pull a model: ollama pull llama2"
    exit 1
fi

# Create necessary directories
echo "📁 Creating directories..."
mkdir -p data/documents data/embeddings data/indexes

# Start backend service in background
echo "🔧 Starting backend service..."
python main.py &
BACKEND_PID=$!

# Wait for backend to start
echo "⏳ Waiting for backend to start..."
sleep 10

# Check if backend is running
if ! curl -s http://localhost:12000/health > /dev/null; then
    echo "❌ Backend failed to start. Check the logs above."
    kill $BACKEND_PID 2>/dev/null
    exit 1
fi

echo "✅ Backend started successfully!"

# Start frontend service
echo "🎨 Starting frontend service..."
python frontend/gradio_app.py &
FRONTEND_PID=$!

# Wait for frontend to start
echo "⏳ Waiting for frontend to start..."
sleep 5

echo "🎉 RAG Document QA Platform is now running!"
echo ""
echo "📍 Access points:"
echo "   🔧 Backend API: http://localhost:12000"
echo "   📚 API Documentation: http://localhost:12000/docs"
echo "   🎨 Frontend Interface: http://localhost:12001"
echo ""
echo "Press Ctrl+C to stop all services"

# Function to cleanup on exit
cleanup() {
    echo ""
    echo "🛑 Stopping services..."
    kill $BACKEND_PID 2>/dev/null
    kill $FRONTEND_PID 2>/dev/null
    echo "✅ All services stopped."
    exit 0
}

# Set trap to cleanup on script exit
trap cleanup SIGINT SIGTERM

# Wait for processes
wait