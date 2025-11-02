#!/bin/bash

# Start RAG Document QA Platform with Docker

echo "🐳 Starting RAG Document QA Platform with Docker..."

# Check if Docker is installed
if ! command -v docker &> /dev/null; then
    echo "❌ Docker is not installed. Please install Docker first."
    exit 1
fi

# Check if Docker Compose is installed
if ! command -v docker-compose &> /dev/null && ! docker compose version &> /dev/null; then
    echo "❌ Docker Compose is not installed. Please install Docker Compose first."
    exit 1
fi

# Create necessary directories
echo "📁 Creating directories..."
mkdir -p data/documents data/embeddings data/indexes

# Build and start services
echo "🔨 Building and starting services..."
if command -v docker-compose &> /dev/null; then
    docker-compose up --build -d
else
    docker compose up --build -d
fi

# Wait for services to start
echo "⏳ Waiting for services to start..."
sleep 30

# Check service health
echo "🔍 Checking service health..."

# Check Ollama
if curl -s http://localhost:11434/api/tags > /dev/null; then
    echo "✅ Ollama service is running"
else
    echo "⚠️  Ollama service is not responding"
fi

# Check Backend
if curl -s http://localhost:12000/health > /dev/null; then
    echo "✅ Backend service is running"
else
    echo "⚠️  Backend service is not responding"
fi

# Check Frontend
if curl -s http://localhost:12001 > /dev/null; then
    echo "✅ Frontend service is running"
else
    echo "⚠️  Frontend service is not responding"
fi

echo ""
echo "🎉 RAG Document QA Platform is now running!"
echo ""
echo "📍 Access points:"
echo "   🔧 Backend API: http://localhost:12000"
echo "   📚 API Documentation: http://localhost:12000/docs"
echo "   🎨 Frontend Interface: http://localhost:12001"
echo ""
echo "📊 To view logs:"
echo "   docker-compose logs -f"
echo ""
echo "🛑 To stop services:"
echo "   docker-compose down"
echo ""
echo "🗑️  To remove all data:"
echo "   docker-compose down -v"