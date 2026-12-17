from pathlib import Path
import os

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

# Dataset paths
RAW_RECIPES_PATH = Path(
    os.getenv("RAW_RECIPES_PATH", str(DATA_DIR / "RAW_recipes.csv"))
)

PROCESSED_CSV_PATH = DATA_DIR / "optimized_recipes_for_rag.csv"

# Vector database
DB_PATH = BASE_DIR / "recipe_db"
COLLECTION_NAME = "recipes"

# Embedding model
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# LLM through Gemenai
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

# Retrieval settings
BATCH_SIZE = 128
TOP_K_DEFAULT = 3
MAX_PREP_MINUTES = 300
MAX_RECIPES = 0.30 
