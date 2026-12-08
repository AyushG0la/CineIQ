"""Loads the bundled starter catalog so the app works with no API key and no network.

Line format (pipe separated, ';' separates list items):
title|year|director|cast|genres|keywords|collection|overview
"""
from __future__ import annotations

from pathlib import Path

from .database.models import Movie
from .database.repository import MovieRepository

N_FIELDS = 8

# Original language of the non-English starter movies (everything else is English).
# TMDB fills this in for imported movies; this only covers the bundled catalog.
_LANG = {
    **dict.fromkeys(
        [
            "3 Idiots", "Dangal", "Taare Zameen Par", "Lagaan", "Zindagi Na Milegi Dobara", "Swades",
            "Dilwale Dulhania Le Jayenge", "Gully Boy", "Gangs of Wasseypur", "Andhadhun", "Drishyam",
        ],
        "hi",
    ),
    **dict.fromkeys(["RRR", "Baahubali: The Beginning", "Baahubali 2: The Conclusion"], "te"),
    **dict.fromkeys(["Parasite", "Memories of Murder", "Oldboy"], "ko"),
    **dict.fromkeys(
        ["Spirited Away", "Princess Mononoke", "My Neighbor Totoro", "Your Name", "Seven Samurai"], "ja"
    ),
    "Pan's Labyrinth": "es",
    "Amélie": "fr",
}


def _items(s: str) -> list[str]:
    return [x.strip() for x in s.split(";") if x.strip()]


def parse_seed_line(line: str) -> Movie:
    parts = [p.strip() for p in line.split("|")]
    if len(parts) != N_FIELDS:
        raise ValueError(f"expected {N_FIELDS} fields, got {len(parts)}: {line[:60]!r}")
    title, year, director, cast, genres, keywords, collection, overview = parts
    return Movie(
        title=title,
        year=int(year),
        director=director,
        cast=_items(cast),
        genres=_items(genres),
        keywords=_items(keywords),
        collection_name=collection or None,
        overview=overview,
        language=_LANG.get(title, "en"),
        source="seed",
    )


def read_seed(path: Path) -> list[Movie]:
    movies = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            movies.append(parse_seed_line(line))
    return movies


def backfill_seed_languages(repo: MovieRepository, path: Path) -> int:
    """Databases created before the language column existed: fill it for starter movies. Safe to repeat."""
    return sum(repo.fill_missing_language(m.title, m.year, m.language) for m in read_seed(path))


def load_seed(repo: MovieRepository, path: Path) -> int:
    movies = read_seed(path)
    for m in movies:
        repo.upsert(m)
    return len(movies)
