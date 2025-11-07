import os
import sys
from pathlib import Path
from langchain_openai import OpenAIEmbeddings
from langchain.text_splitter import CharacterTextSplitter
from langchain_pinecone import PineconeVectorStore
from dotenv import load_dotenv

print("🕉️  Beginning the sacred embedding ritual...")

# Load our secret keys from a local .env file
load_dotenv()

# Validate environment variables
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")

if not OPENAI_API_KEY:
    print("❌ ERROR: OPENAI_API_KEY is not set in environment variables")
    sys.exit(1)

if not PINECONE_API_KEY:
    print("❌ ERROR: PINECONE_API_KEY is not set in environment variables")
    sys.exit(1)

# --- 1. The Sacred Scroll ---
print("📜 Reading the sacred scroll (Bhagavad Gita)...")
knowledge_file = Path("knowledge/bhagavad_gita.txt")

if not knowledge_file.exists():
    print(f"❌ ERROR: File not found: {knowledge_file.absolute()}")
    sys.exit(1)

try:
    with open(knowledge_file, "r", encoding="utf-8") as f:
        sacred_text = f.read()
    
    if not sacred_text.strip():
        print("❌ ERROR: The sacred scroll is empty")
        sys.exit(1)
    
    print(f"✅ Successfully read {len(sacred_text)} characters from the scroll")
except Exception as e:
    print(f"❌ ERROR: Failed to read the sacred scroll: {e}")
    sys.exit(1)

# --- 2. The Divine Scribe ---
# We break the long text into smaller, meaningful verses.
print("✒️  Dividing the scroll into sacred verses...")
try:
    text_splitter = CharacterTextSplitter(
        separator="\n\n",  # Split by double newlines (paragraphs)
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    documents = text_splitter.split_text(sacred_text)
    
    if not documents:
        print("❌ ERROR: No documents were created from the text")
        sys.exit(1)
    
    print(f"✅ The scroll has been divided into {len(documents)} sacred verses.")
except Exception as e:
    print(f"❌ ERROR: Failed to split text: {e}")
    sys.exit(1)

# --- 3. The Divine Alchemist ---
# We prepare the tool to convert words into divine energy (vectors).
print("🔮 Initializing the Divine Alchemist (Embeddings Model)...")
try:
    embeddings_model = OpenAIEmbeddings(
        model="text-embedding-3-small",
        openai_api_key=OPENAI_API_KEY
    )
    print("✅ Embeddings model initialized successfully")
except Exception as e:
    print(f"❌ ERROR: Failed to initialize embeddings model: {e}")
    sys.exit(1)

# --- 4. The Offering to the Divine Library ---
# We will now send these verses to Pinecone to be stored forever.
index_name = os.getenv("PINECONE_INDEX_NAME", "jyotai-brahmin-gpt")

print(f"🔑 Accessing the Divine Library (Pinecone Index: {index_name})...")
try:
    # This command connects to Pinecone and creates a new index if it doesn't exist.
    # Then, it takes our documents, converts them to vectors using the Alchemist,
    # and stores them in our Magical Index.
    vectorstore = PineconeVectorStore.from_texts(
        texts=documents,
        embedding=embeddings_model,
        index_name=index_name
    )
    print("✅ VICTORY! The wisdom of the Bhagavad Gita has been embedded.")
    print("Brahmin GPT is now one step closer to true enlightenment.")
except Exception as e:
    print(f"❌ ERROR: Failed to upload to Pinecone: {e}")
    print("Please check your PINECONE_API_KEY and ensure the index exists or can be created.")
    sys.exit(1)