"""Coordinates repository, embedder, TMDB and recommender. The UI talks only to this class."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable

from ..database.models import Movie, WatchInfo
from ..database.repository import MovieRepository, normalize_title
from ..recommender.base import Recommendation, Recommender
from ..recommender.embeddings import Embedder
from ..recommender.hybrid import HybridRecommender
from ..recommender.text import movie_text
from ..recommender.weights import Weights
from .ingestion import Ingestor
from .tmdb_client import TMDBClient, TMDBError


@dataclass
class TMDBCandidate:
    tmdb_id: int
    title: str
    year: int | None
    overview: str
    popularity: float
    already_local: bool

    @property
    def label(self) -> str:
        return f"{self.title} ({self.year})" if self.year else self.title


class MovieService:
    WATCH_TTL_SECONDS = 12 * 3600

    def __init__(
        self,
        repo: MovieRepository,
        embedder: Embedder,
        tmdb: TMDBClient | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.repo = repo
        self.embedder = embedder
        self.tmdb = tmdb
        self._clock = clock
        self._recommender: HybridRecommender | None = None
        self._watch_cache: dict[tuple[int, str], tuple[float, WatchInfo]] = {}

    # ------------------------------------------------------------- embeddings
    def ensure_embeddings(
        self, batch_size: int = 64, progress: Callable[[int, int], None] | None = None
    ) -> int:
        """Embed every movie that has no vector for the current model. Returns how many were done."""
        ids = self.repo.ids_needing_embedding(self.embedder.name)
        for i in range(0, len(ids), batch_size):
            chunk = ids[i : i + batch_size]
            movies = self.repo.get_many(chunk)
            vecs = self.embedder.encode([movie_text(m) for m in movies])
            self.repo.set_embeddings(self.embedder.name, {m.id: v for m, v in zip(movies, vecs)})
            if progress:
                progress(min(i + batch_size, len(ids)), len(ids))
        if ids:
            self.invalidate()
        return len(ids)

    def invalidate(self) -> None:
        self._recommender = None

    def get_recommender(self) -> HybridRecommender:
        if self._recommender is None:
            ids, matrix = self.repo.load_embeddings(self.embedder.name)
            self._recommender = HybridRecommender(self.repo.get_many(ids), ids, matrix)
        return self._recommender

    # ------------------------------------------------------------------- core
    def search(self, query: str, limit: int = 10) -> list[Movie]:
        return self.repo.search(query, limit)

    def recommend(
        self,
        movie_id: int,
        k: int = 10,
        weights: Weights | None = None,
        one_per_franchise: bool = True,
    ) -> list[Recommendation]:
        return self.get_recommender().recommend(
            movie_id, k=k, weights=weights, one_per_franchise=one_per_franchise
        )

    # ------------------------------------------------------------------- TMDB
    @property
    def tmdb_enabled(self) -> bool:
        return self.tmdb is not None

    def search_tmdb(self, query: str) -> list[TMDBCandidate]:
        """Multi-match disambiguation: exact title matches first, then by popularity."""
        if self.tmdb is None:
            return []
        wanted = normalize_title(query)
        out: list[TMDBCandidate] = []
        for raw in self.tmdb.search_movies(query):
            release = (raw.get("release_date") or "")[:4]
            probe = Movie(
                title=raw.get("title") or "",
                year=int(release) if release.isdigit() else None,
                tmdb_id=raw.get("id"),
            )
            out.append(
                TMDBCandidate(
                    tmdb_id=raw["id"],
                    title=probe.title,
                    year=probe.year,
                    overview=raw.get("overview") or "",
                    popularity=float(raw.get("popularity") or 0.0),
                    already_local=self.repo.find_existing(probe) is not None,
                )
            )
        out.sort(key=lambda c: (normalize_title(c.title) != wanted, -c.popularity))
        return out

    # ------------------------------------------------------------ where to watch
    def where_to_watch(self, movie_id: int, region: str = "IN") -> WatchInfo | None:
        """Streaming / rent / buy options in `region`, cached for 12 hours.

        Returns None when TMDB isn't configured or the movie can't be matched to a TMDB entry.
        """
        if self.tmdb is None:
            return None
        key = (movie_id, region.upper())
        hit = self._watch_cache.get(key)
        if hit and self._clock() - hit[0] < self.WATCH_TTL_SECONDS:
            return hit[1]
        movie = self.repo.get(movie_id)
        if movie is None:
            return None
        tmdb_id = movie.tmdb_id or self._resolve_tmdb_id(movie)
        if tmdb_id is None:
            return None
        info = self.tmdb.get_watch_providers(tmdb_id, region)
        self._watch_cache[key] = (self._clock(), info)
        return info

    def _resolve_tmdb_id(self, movie: Movie) -> int | None:
        """Starter-catalog movies have no TMDB id yet: find it by title + year and remember it."""
        wanted = normalize_title(movie.title)
        for raw in self.tmdb.search_movies(movie.title, year=movie.year):
            release = (raw.get("release_date") or "")[:4]
            same_year = movie.year is None or (release.isdigit() and abs(int(release) - movie.year) <= 1)
            if same_year and normalize_title(raw.get("title") or "") == wanted:
                self.repo.set_tmdb_id(movie.id, raw["id"])
                return raw["id"]
        return None

    def add_from_tmdb(self, tmdb_id: int) -> Movie:
        if self.tmdb is None:
            raise TMDBError("TMDB is not configured.")
        local_id, _, _ = Ingestor(self.repo, self.tmdb).ingest_tmdb_id(tmdb_id)
        self.ensure_embeddings()
        self.invalidate()
        movie = self.repo.get(local_id)
        assert movie is not None
        return movie
