import os
import torch
import chromadb
from llama_index.core import VectorStoreIndex, StorageContext, Settings
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# Suppress the huggingface tokenizer warning
os.environ["TOKENIZERS_PARALLELISM"] = "false"

print("🔄 Waking up the IIT Jodhpur AI Assistant...")

# 1. SETUP LLM (Make sure Ollama is running in the background!)
Settings.llm = Ollama(
    model="llama3.2:1b", # Change this if you used a different model name
    request_timeout=360.0
)

# 2. SETUP EMBEDDINGS (Must match the one used for indexing)
device = "cuda" if torch.cuda.is_available() else "cpu"
Settings.embed_model = HuggingFaceEmbedding(
    model_name="BAAI/bge-small-en-v1.5",
    device=device
)

# 3. CONNECT TO DATABASE
db = chromadb.PersistentClient(path="./chroma_db")
chroma_collection = db.get_or_create_collection("iitj_rules")
vector_store = ChromaVectorStore(chroma_collection=chroma_collection)

# Load the index from the database
index = VectorStoreIndex.from_vector_store(vector_store)

# 4. CONFIGURE THE SEARCH ENGINE
# similarity_top_k=5 means it will grab the 5 most relevant paragraphs to read
query_engine = index.as_query_engine(
    similarity_top_k=5, 
    streaming=True # Streams the text like ChatGPT
)

# 5. THE SYSTEM PROMPT (The Guardrails)
SYSTEM_PROMPT = """
You are the official IIT Jodhpur Administrative Assistant.
RULES:
1. ONLY use the provided context to answer the question.
2. If the answer is not in the context, say "I cannot find a specific rule for this in the current database." Do not guess.
3. ALWAYS cite the filename for every rule you mention.
4. If documents conflict, trust the one with the most recent year.
"""

print("\n✅ System Ready!")
print("--------------------------------------------------")

# 6. THE CHAT LOOP
# 6. THE CHAT LOOP
while True:
    user_query = input("\n🤔 Ask a question about IITJ rules (or type 'exit'): ")
    if user_query.lower() in ['exit', 'quit']:
        break
    
    print("\n📝 RESPONSE:")
    full_prompt = f"{SYSTEM_PROMPT}\n\nUser Question: {user_query}"
    
    response = query_engine.query(full_prompt)
    response.print_response_stream()
    
    # --- ADD THIS TO SEE WHAT IT'S READING ---
    print("\n\n🔍 --- UNDER THE HOOD (SOURCES USED) ---")
    for i, node in enumerate(response.source_nodes):
        filename = node.metadata.get('filename', 'Unknown')
        print(f"\nSnippet {i+1} from {filename}:")
        # Print the first 200 characters of the text it found
        print(f"\"{node.text[:200]}...\"")
    print("\n--------------------------------------------------")