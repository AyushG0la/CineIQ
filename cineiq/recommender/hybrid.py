"""Hybrid content-based recommender: embedding similarity + weighted metadata signals."""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

from ..database.models import Movie
from .base import Recommendation, Recommender
from .franchise import apply_franchise_rules
from .metadata import MovieFeatures, metadata_breakdown
from .weights import COMPONENTS, Weights


class MovieNotIndexedError(KeyError):
    """The seed movie has no embedding yet."""


class HybridRecommender(Recommender):
    def __init__(
        self,
        movies: Iterable[Movie],
        ids: Sequence[int],
        matrix: np.ndarray,
        weights: Weights | None = None,
    ) -> None:
        by_id = {m.id: m for m in movies}
        keep = [i for i, mid in enumerate(ids) if mid in by_id]
        self._ids = [ids[i] for i in keep]
        self._matrix = np.asarray(matrix, dtype=np.float32)[keep] if len(keep) else np.zeros((0, 0), np.float32)
        self._movies = {mid: by_id[mid] for mid in self._ids}
        self._row = {mid: n for n, mid in enumerate(self._ids)}
        self._features = {mid: MovieFeatures.from_movie(m) for mid, m in self._movies.items()}
        self.weights = weights or Weights()

    def row_of(self, movie_id: int) -> int:
        return self._row[movie_id]

    @property
    def ids(self) -> list[int]:
        return self._ids

    @property
    def matrix(self) -> np.ndarray:
        return self._matrix

    @property
    def movies(self) -> dict[int, Movie]:
        return self._movies

    def __len__(self) -> int:
        return len(self._ids)

    def __contains__(self, movie_id: int) -> bool:
        return movie_id in self._row

    def recommend(
        self,
        movie_id: int,
        k: int = 10,
        weights: Weights | None = None,
        one_per_franchise: bool = True,
        exclude_seed_franchise: bool = True,
        media_type: str | None = None,
        **_ignored,
    ) -> list[Recommendation]:
        if movie_id not in self._row:
            raise MovieNotIndexedError(movie_id)
        w = (weights or self.weights).normalized()
        seed_row = self._row[movie_id]
        seed = self._movies[movie_id]
        seed_feat = self._features[movie_id]

        cos = self._matrix @ self._matrix[seed_row]
        cand_rows = [
            i
            for i in range(len(self._ids))
            if i != seed_row and (media_type is None or self._movies[self._ids[i]].media_type == media_type)
        ]
        if not cand_rows:
            return []

        # Cosine is rescaled per query to 0..1 so it is on the same footing as the metadata signals.
        cand_cos = cos[cand_rows]
        lo, hi = float(cand_cos.min()), float(cand_cos.max())
        span = hi - lo
        emb_norm = (cand_cos - lo) / span if span > 1e-9 else np.zeros_like(cand_cos)

        results: list[Recommendation] = []
        for pos, row in enumerate(cand_rows):
            cid = self._ids[row]
            parts = metadata_breakdown(seed_feat, self._features[cid])
            parts["embedding"] = float(emb_norm[pos])
            score = sum(getattr(w, name) * parts[name] for name in COMPONENTS)
            results.append(
                Recommendation(
                    movie=self._movies[cid],
                    score=float(score),
                    cosine=float(cand_cos[pos]),
                    breakdown={name: parts[name] for name in COMPONENTS},
                )
            )

        results.sort(key=lambda r: (-r.score, r.movie.title))
        results = apply_franchise_rules(
            results, seed, lambda r: r.movie, one_per_franchise, exclude_seed_franchise
        )
        return results[:k]
