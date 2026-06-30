"""Central settings for ParsiShop-RAG. Change things here, not across files."""
from pathlib import Path

ROOT = Path(__file__).parent

# --- data --------------------------------------------------------------------
# Put the unzipped Kaggle folder (with the two CSVs) here:  parsishop-rag/archive/
ARCHIVE_DIR = ROOT / "archive"
CHROMA_DIR = ROOT / "chroma_db"          # the vector DB (git-ignored)

# How many reviews to embed.
# START SMALL: 5000 runs in a couple of minutes and proves the whole pipeline.
# Once the demo works end-to-end, raise this to 100_000, delete the chroma_db
# folder, and re-run overnight for the real thing.
MAX_REVIEWS = 5000

# --- embedding model ---------------------------------------------------------
EMBED_MODEL = "intfloat/multilingual-e5-base"   # use ...-small if CPU is too slow
QUERY_PREFIX = "query: "
PASSAGE_PREFIX = "passage: "

# --- generation provider -----------------------------------------------------
# Gemini's free tier returns 0 quota for our account (region-ineligible from Iran),
# so v0 generates with a provider that actually works behind the VPN.
# Switch providers by changing this one word (same idea as your chatbot's llm.py).
GEN_PROVIDER = "groq"   # "groq" | "openrouter" | "cerebras" | "gemini"

GEN_PROVIDERS = {
    "groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.3-70b-versatile",
        "env": "GROQ_API_KEY",
    },
    "openrouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "model": "meta-llama/llama-3.3-70b-instruct",
        "env": "OPENROUTER_API_KEY",
    },
    "cerebras": {
        "base_url": "https://api.cerebras.ai/v1",
        "model": "llama-3.3-70b",
        "env": "CEREBRAS_API_KEY",
    },
    "gemini": {  # kept for when an eligible account/region is available
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "model": "gemini-2.0-flash",
        "env": "GEMINI_API_KEY",
    },
}
