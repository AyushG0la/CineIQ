from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from ..database.models import Movie


@dataclass
class Recommendation:
    movie: Movie
    score: float  # final weighted score, 0..1
    cosine: float  # raw embedding cosine similarity to the seed movie
    breakdown: dict[str, float] = field(default_factory=dict)  # each component, 0..1


class Recommender(ABC):
    """Anything that can recommend movies similar to a seed movie.

    The service layer depends on this abstraction (Dependency Inversion), so a
    different engine can be dropped in without touching the UI or the database.
    """

    @abstractmethod
    def recommend(self, movie_id: int, k: int = 10, **options) -> list[Recommendation]:
        ...
