import os



DATA_DIR = "data"

CSV_PATH = os.path.join(DATA_DIR, "tmdb_5000_movies.csv")
MOVIES_METADATA_PATH = os.path.join(DATA_DIR, "movies_metadata.parquet")
FAISS_INDEX_PATH = os.path.join(DATA_DIR, "faiss_index.bin")
CHUNKS_METADATA_PATH = os.path.join(DATA_DIR, "chunks_metadata.json")
METADATA_PATH = os.path.join(DATA_DIR, "movies_metadata.parquet")


#  MODÈLES


EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
GROQ_MODEL_NAME = "openai/gpt-oss-120b"


#  CLÉ API (chargée via .env)


from dotenv import load_dotenv
load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

#  PARAMÈTRES RAG


TOP_K_CHUNKS = 40         
MAX_MOVIES_RETURNED = 10  
MAX_CHUNKS_PER_MOVIE = 2  



CONTEXT_FILE = "context.txt"
