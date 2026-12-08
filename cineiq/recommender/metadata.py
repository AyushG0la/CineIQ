"""Metadata similarity. Every function returns a number in [0, 1] so signals can be mixed."""
from __future__ import annotations

from dataclasses import dataclass
from typing import AbstractSet

from ..database.models import Movie


def _norm_set(items) -> frozenset[str]:
    return frozenset(s.strip().lower() for s in items if s and s.strip())


@dataclass(frozen=True)
class MovieFeatures:
    genres: frozenset[str]
    keywords: frozenset[str]
    cast: frozenset[str]
    directors: frozenset[str]
    year: int | None

    @classmethod
    def from_movie(cls, m: Movie) -> "MovieFeatures":
        return cls(_norm_set(m.genres), _norm_set(m.keywords), _norm_set(m.cast), _norm_set(m.directors), m.year)


def jaccard(a: AbstractSet[str], b: AbstractSet[str]) -> float:
    """|A ∩ B| / |A ∪ B|. 1.0 = identical sets, 0.0 = nothing shared."""
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def overlap_coefficient(a: AbstractSet[str], b: AbstractSet[str]) -> float:
    """|A ∩ B| / min(|A|, |B|). Kinder than Jaccard for short lists such as top-billed cast."""
    if not a or not b:
        return 0.0
    return len(a & b) / min(len(a), len(b))


def year_closeness(y1: int | None, y2: int | None, scale: int = 30) -> float:
    """1.0 for the same year, falling linearly to 0.0 at `scale` years apart."""
    if y1 is None or y2 is None:
        return 0.0
    return max(0.0, 1.0 - abs(y1 - y2) / scale)


def metadata_breakdown(seed: MovieFeatures, cand: MovieFeatures) -> dict[str, float]:
    return {
        "genre": jaccard(seed.genres, cand.genres),
        "director": 1.0 if seed.directors & cand.directors else 0.0,
        "cast": overlap_coefficient(seed.cast, cand.cast),
        "keyword": jaccard(seed.keywords, cand.keywords),
        "year": year_closeness(seed.year, cand.year),
    }
