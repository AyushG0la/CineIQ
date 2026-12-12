"""Data-quality rules. Anything returned here lands in the admin review queue."""
from __future__ import annotations

from ..database.models import Movie

MIN_OVERVIEW_CHARS = 40


def validate_movie(m: Movie) -> list[str]:
    reasons: list[str] = []
    if not m.title.strip():
        reasons.append("missing title")
    if m.year is None:
        reasons.append("missing release year")
    elif not (1888 <= m.year <= 2100):
        reasons.append(f"implausible year ({m.year})")
    if not m.overview.strip():
        reasons.append("missing overview")
    elif len(m.overview.strip()) < MIN_OVERVIEW_CHARS:
        reasons.append("overview too short for good embeddings")
    if not m.genres:
        reasons.append("no genres")
    if not m.director and not m.is_series:  # many series (anime, Indian shows) have no listed creator
        reasons.append("no director")
    if m.source == "tmdb" and not m.poster_path:
        reasons.append("no poster")
    return reasons
