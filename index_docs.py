import os
import re
import torch
import chromadb
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext, Settings
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# ==========================================
# 1. GPU & MEMORY SETUP
# ==========================================
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\n🔥 Initializing Embedding Model on: {device.upper()}")
if device == "cpu":
    print("⚠️ WARNING: CUDA not detected! This will run slowly on System RAM.")
    print("To fix: pip uninstall torch -y && pip install torch --index-url https://download.pytorch.org/whl/cu121\n")

# Initialize the embedding model on the correct device
Settings.embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5",
    device=device
)

# RAM/VRAM Protections
Settings.chunk_size = 512       # Smaller text chunks = less RAM usage
Settings.chunk_overlap = 50     # Keeps context between paragraphs
Settings.embed_batch_size = 16  # Sends chunks to GPU in small batches, preventing crashes

# ==========================================
# 2. METADATA EXTRACTOR (Option B)
# ==========================================
def filename_metadata_extractor(filepath):
    """Extracts the year from the filename to prioritize newer rules."""
    filename = os.path.basename(filepath)
    # Search for a 4-digit year (e.g., "Statutes_2017.pdf")
    year_match = re.search(r'(19|20)\d{2}', filename)
    year = int(year_match.group(0)) if year_match else 2000 # Default to 2000
    return {"filename": filename, "year": year}

# ==========================================
# 3. LOAD DOCUMENTS
# ==========================================
print("📂 Loading PDFs from ./searchable_pdfs...")
reader = SimpleDirectoryReader(
    input_dir="./searchable_pdfs", 
    file_metadata=filename_metadata_extractor
)
documents = reader.load_data()
print(f"✅ Loaded {len(documents)} pages into memory.")

# ==========================================
# 4. SETUP CHROMADB STORAGE
# ==========================================
print("💾 Setting up ChromaDB local storage...")
db = chromadb.PersistentClient(path="./chroma_db")
chroma_collection = db.get_or_create_collection("iitj_rules")
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
storage_context = StorageContext.from_defaults(vector_store=vector_store)


# ==========================================
# 5. CREATE INDEX (Anti-Freeze Version)
# ==========================================
import os
os.environ["TOKENIZERS_PARALLELISM"] = "false" # Fixes the Windows freeze bug

print("\n⚡ Initializing Empty Database...")
# Create an empty index first
index = VectorStoreIndex.from_vector_store(
    vector_store=vector_store,
    embed_model=Settings.embed_model
)

print("🧠 Processing and Embedding documents one-by-one...")
for i, doc in enumerate(documents):
    filename = doc.metadata.get('filename', 'Unknown')
    print(f"   [{i+1}/{len(documents)}] Embedding {filename}...")
    index.insert(doc) # Processes one document at a time

print("\n🎉 Indexing complete! Database saved in ./chroma_db")
print("You can now run chat.py to ask questions!")