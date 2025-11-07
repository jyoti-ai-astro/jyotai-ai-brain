import os
import logging
import traceback
from typing import Optional
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from openai import OpenAI
from langchain_openai import OpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# -------------------
# Config (Your superior version)
# -------------------
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "jyotai-brahmin-gpt")
FRONTEND_URL = os.getenv("FRONTEND_URL", "https://jyotai-v2-git-main-jyoti-ais-projects.vercel.app")

# Validate required environment variables
if not OPENAI_API_KEY:
    logger.error("OPENAI_API_KEY is not set")
    raise ValueError("OPENAI_API_KEY environment variable is required")

if not PINECONE_API_KEY:
    logger.warning("PINECONE_API_KEY is not set. Vector search may fail.")

# Initialize OpenAI client
try:
    client = OpenAI(api_key=OPENAI_API_KEY)
    logger.info("OpenAI client initialized successfully")
except Exception as e:
    logger.error(f"Failed to initialize OpenAI client: {e}")
    raise

# Initialize FastAPI app
app = FastAPI(title="Brahmin GPT API", version="1.0.0")

# -------------------
# CORS (Your superior version)
# -------------------
origins = [
    FRONTEND_URL,
    "https://jyotai-v2.vercel.app",
    "http://localhost:3000",
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

# -------------------
# Schema (Your superior version)
# -------------------
class PredictionRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The user's question")
    dob: Optional[str] = Field(None, description="Date of birth")
    name: Optional[str] = Field(None, description="User's name")

# -------------------
# RAG System Setup (The Divine Connection)
# -------------------
vectorstore: Optional[PineconeVectorStore] = None
embeddings_model: Optional[OpenAIEmbeddings] = None

def initialize_vectorstore():
    """Initialize the vectorstore connection. Called lazily to avoid startup failures."""
    global vectorstore, embeddings_model
    if vectorstore is None:
        try:
            if not PINECONE_API_KEY:
                logger.warning("PINECONE_API_KEY not set. Vector search disabled.")
                return None
            embeddings_model = OpenAIEmbeddings(model="text-embedding-3-small", openai_api_key=OPENAI_API_KEY)
            vectorstore = PineconeVectorStore(
                index_name=PINECONE_INDEX_NAME,
                embedding=embeddings_model
            )
            logger.info(f"Vectorstore initialized successfully with index: {PINECONE_INDEX_NAME}")
        except Exception as e:
            logger.error(f"Failed to initialize vectorstore: {e}")
            raise
    return vectorstore

# -------------------
# Routes
# -------------------
@app.get("/")
def health():
    """Health check endpoint"""
    return {
        "status": "Brahmin GPT is awake and enlightened.",
        "openai_configured": bool(OPENAI_API_KEY),
        "pinecone_configured": bool(PINECONE_API_KEY)
    }

@app.get("/health")
def detailed_health():
    """Detailed health check with component status"""
    health_status = {
        "status": "healthy",
        "openai": {"configured": bool(OPENAI_API_KEY)},
        "pinecone": {"configured": bool(PINECONE_API_KEY), "index": PINECONE_INDEX_NAME}
    }
    
    # Test vectorstore connection if configured
    if PINECONE_API_KEY:
        try:
            vs = initialize_vectorstore()
            if vs:
                health_status["pinecone"]["connected"] = True
            else:
                health_status["pinecone"]["connected"] = False
        except Exception as e:
            health_status["pinecone"]["connected"] = False
            health_status["pinecone"]["error"] = str(e)
    
    return health_status

@app.post("/api/predict")
def predict(req: PredictionRequest):
    """
    Predict endpoint that uses RAG to answer questions based on Bhagavad Gita.
    """
    # Validate input
    if not req.question or not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")
    
    try:
        context = ""
        # --- THIS IS THE UPGRADE: We now search for wisdom before asking the AI ---
        vs = initialize_vectorstore()
        if vs:
            try:
                logger.info(f"🔎 Searching the sacred library for wisdom related to: '{req.question[:50]}...'")
                relevant_verses = vs.similarity_search(req.question.strip(), k=4)
                context = "\n\n".join([doc.page_content for doc in relevant_verses])
                logger.info(f"📚 Found {len(relevant_verses)} relevant verses.")
            except Exception as e:
                logger.warning(f"Vector search failed: {e}. Continuing without context.")
                context = ""
        else:
            logger.warning("Vectorstore not available. Answering without RAG context.")
        # --- END OF UPGRADE ---

        # Build system prompt
        if context:
            system_prompt = (
                "You are Brahmin GPT, a divine sage and Vedic astrologer. "
                "You provide profound, wise, and comforting answers. "
                "Crucially, you MUST base your answer PRIMARILY on the following sacred verses provided from the Bhagavad Gita. "
                "Weave these timeless truths into your response to the user's question. Address the user by their name."
            )
        else:
            system_prompt = (
                "You are Brahmin GPT, a divine sage and Vedic astrologer. "
                "You provide profound, wise, and comforting answers based on Vedic wisdom and the Bhagavad Gita. "
                "Address the user by their name."
            )

        # Build user context
        user_context_parts = []
        if context:
            user_context_parts.append(f"SACRED CONTEXT FROM THE BHAGAVAD GITA:\n---\n{context}\n---\n")
        if req.name:
            user_context_parts.append(f"User's Name: {req.name}")
        if req.dob:
            user_context_parts.append(f"User's DOB: {req.dob}")
        user_context_parts.append(f"User's Question: {req.question}")
        
        user_context = "\n\n".join(user_context_parts)

        # Call OpenAI API
        logger.info(f"Calling OpenAI API with model: {MODEL}")
        chat = client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_context},
            ],
            temperature=0.7,
        )

        if not chat.choices or not chat.choices[0].message.content:
            raise HTTPException(status_code=500, detail="No response from OpenAI")

        prediction = chat.choices[0].message.content
        logger.info("Successfully generated prediction")
        return {"prediction": prediction}

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in predict endpoint: {e}", exc_info=True)
        traceback.print_exc()
        return JSONResponse(
            status_code=500,
            content={"error": "The divine oracle encountered an error. Please try again.", "detail": str(e)}
        )