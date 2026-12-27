import os
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
DOCS_DIR = DATA_DIR / "docs"
DB_PATH = Path(os.environ.get("COPILOT_DB", DATA_DIR / "analytics.db"))
GOLD_PATH = DATA_DIR / "gold_questions.jsonl"
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:7b")      # already on Hamza's PC
OLLAMA_EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")
USE_OLLAMA = os.environ.get("USE_OLLAMA", "auto")  # auto | on | off
TOP_K = int(os.environ.get("TOP_K", "5"))
