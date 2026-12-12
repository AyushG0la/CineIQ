"""Central configuration. Everything can be overridden with environment variables."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

DB_PATH = Path(os.environ.get("CINEIQ_DB", DATA_DIR / "cineiq.db"))
SEED_PATH = DATA_DIR / "seed_movies.txt"
SEED_SERIES_PATH = DATA_DIR / "seed_series.txt"
EVAL_PATH = DATA_DIR / "eval_pairs.json"

# "sbert" = Sentence-Transformers (real semantic embeddings)
# "hash"  = tiny offline fallback used by tests / when the model cannot be downloaded
EMBEDDER_KIND = os.environ.get("CINEIQ_EMBEDDER", "sbert").lower()
EMBEDDING_MODEL = os.environ.get("CINEIQ_MODEL", "all-MiniLM-L6-v2")
