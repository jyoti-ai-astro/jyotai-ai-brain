#!/bin/bash
# Quick setup script for Brahmin GPT

echo "🚀 Setting up Brahmin GPT..."

# Check if .env exists
if [ ! -f .env ]; then
    echo "📝 Creating .env file..."
    cat > .env << EOF
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_MODEL=gpt-4o
PINECONE_API_KEY=your_pinecone_api_key_here
PINECONE_INDEX_NAME=jyotai-brahmin-gpt
FRONTEND_URL=https://jyotai-v2-git-main-jyoti-ais-projects.vercel.app
EOF
    echo "✅ Created .env file. Please edit it with your API keys!"
else
    echo "✅ .env file already exists"
fi

# Install dependencies
echo "📦 Installing dependencies..."
pip install -r requirements.txt

echo ""
echo "✅ Setup complete! Next steps:"
echo "1. Edit .env file with your API keys"
echo "2. Run: python embed.py (to embed the knowledge base)"
echo "3. Run: uvicorn main:app --reload"

