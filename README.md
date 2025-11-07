# Brahmin GPT - AI Brain

A FastAPI-based RAG (Retrieval-Augmented Generation) system that provides Vedic wisdom and astrological guidance based on the Bhagavad Gita.

## Features

- 🤖 **AI-Powered Responses**: Uses OpenAI GPT models for intelligent responses
- 📚 **RAG System**: Retrieves relevant verses from Bhagavad Gita using Pinecone vector search
- 🔍 **Semantic Search**: Finds the most relevant verses based on user questions
- 🌐 **RESTful API**: FastAPI-based API with proper error handling and logging
- ✅ **Production Ready**: Includes health checks, input validation, and comprehensive error handling

## Prerequisites

- Python 3.8+
- OpenAI API key
- Pinecone API key (optional - app will work without it but without RAG context)
- A Pinecone index (will be created automatically if it doesn't exist)

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd jyotai-ai-brain
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up environment variables:
```bash
cp .env.example .env
# Edit .env and add your API keys
```

Required environment variables:
- `OPENAI_API_KEY` - Your OpenAI API key (required)
- `PINECONE_API_KEY` - Your Pinecone API key (optional but recommended)
- `PINECONE_INDEX_NAME` - Name of your Pinecone index (default: "jyotai-brahmin-gpt")
- `OPENAI_MODEL` - OpenAI model to use (default: "gpt-4o")
- `FRONTEND_URL` - Frontend URL for CORS (optional)

## Setup

### 1. Embed the Knowledge Base

First, embed the Bhagavad Gita text into Pinecone:

```bash
python embed.py
```

This will:
- Read the Bhagavad Gita text from `knowledge/bhagavad_gita.txt`
- Split it into chunks
- Generate embeddings using OpenAI
- Upload to Pinecone

### 2. Run the API Server

Start the FastAPI server:

```bash
uvicorn main:app --reload --host 0.0.0.0 --port 8000
```

The API will be available at `http://localhost:8000`

## API Endpoints

### Health Check
```bash
GET /
```
Returns basic health status.

### Detailed Health Check
```bash
GET /health
```
Returns detailed health status including component connectivity.

### Predict (Ask Questions)
```bash
POST /api/predict
Content-Type: application/json

{
  "question": "What is the meaning of life?",
  "name": "John Doe",
  "dob": "1990-01-01"
}
```

Response:
```json
{
  "prediction": "Based on the Bhagavad Gita..."
}
```

## Project Structure

```
jyotai-ai-brain/
├── main.py              # FastAPI application
├── embed.py             # Script to embed knowledge base
├── requirements.txt     # Python dependencies
├── .env.example        # Environment variables template
├── .gitignore          # Git ignore rules
└── knowledge/
    └── bhagavad_gita.txt  # Source text for embeddings
```

## Error Handling

The application includes comprehensive error handling:

- **Environment Validation**: Checks for required API keys at startup
- **Input Validation**: Validates request payloads using Pydantic
- **Graceful Degradation**: Works without Pinecone (without RAG context)
- **Detailed Logging**: Logs all operations for debugging
- **Error Messages**: Provides helpful error messages

## Development

### Running Tests

```bash
# Test the health endpoint
curl http://localhost:8000/

# Test the predict endpoint
curl -X POST http://localhost:8000/api/predict \
  -H "Content-Type: application/json" \
  -d '{"question": "What is dharma?"}'
```

### Logging

The application uses Python's logging module. Logs are output to stdout with timestamps and log levels.

## Troubleshooting

### Pinecone Connection Issues
- Verify your `PINECONE_API_KEY` is correct
- Check that the index name matches your Pinecone index
- Ensure your Pinecone account has the necessary permissions

### OpenAI API Issues
- Verify your `OPENAI_API_KEY` is correct
- Check your OpenAI account has sufficient credits
- Ensure the model name is correct

### File Not Found Errors
- Ensure `knowledge/bhagavad_gita.txt` exists
- Check file permissions

## License

[Add your license here]

## Contributing

[Add contribution guidelines here]

