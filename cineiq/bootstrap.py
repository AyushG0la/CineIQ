"""Shared start-up for the public app and the admin app (no Streamlit imports at module level)."""
from __future__ import annotations

import os
from typing import Callable

from . import config
from .database.repository import MovieRepository
from .recommender import get_embedder
from .seed import backfill_seed_languages, load_seed, load_seed_series
from .services import MovieService, TMDBClient

SecretReader = Callable[[str], "str | None"]


def secret(name: str) -> str | None:
    """Streamlit secrets first, then environment variables. Never fails if there is no secrets file.

    Set CINEIQ_IGNORE_SECRETS=1 to read environment variables only (the test suite does this, so a real
    .streamlit/secrets.toml on your PC can never change test results or reach the live TMDB API)."""
    if os.environ.get("CINEIQ_IGNORE_SECRETS") == "1":
        return os.environ.get(name)
    try:
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.environ.get(name)


def build_service(read_secret: SecretReader = secret) -> tuple[MovieService, str | None]:
    """Open (or create) the database, make sure every movie has an embedding, wire up TMDB if a key exists.

    Returns (service, notice). `notice` is set when the real embedding model could not be loaded.
    """
    repo = MovieRepository(config.DB_PATH)
    if repo.count() == 0:
        load_seed(repo, config.SEED_PATH)
    backfill_seed_languages(repo, config.SEED_PATH)
    load_seed_series(repo, config.SEED_SERIES_PATH)
    embedder, notice = get_embedder(config.EMBEDDER_KIND, config.EMBEDDING_MODEL)
    key = read_secret("TMDB_API_KEY")
    service = MovieService(repo, embedder, TMDBClient(key) if key else None)
    service.ensure_embeddings()
    return service, notice
