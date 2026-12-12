"""Pull movies from TMDB into the local database and flag the ones that look wrong."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from ..database.repository import MovieRepository
from .tmdb_client import TMDBClient, TMDBError
from .validation import validate_movie


@dataclass
class IngestResult:
    added: int = 0
    updated: int = 0
    flagged: int = 0
    errors: list[str] = field(default_factory=list)

    def merge(self, other: "IngestResult") -> None:
        self.added += other.added
        self.updated += other.updated
        self.flagged += other.flagged
        self.errors += other.errors


def year_filters(year: int, media_type: str, min_votes: int) -> dict:
    """TMDB discover filters for titles first released / aired in one calendar year."""
    field_ = "first_air_date" if media_type == "series" else "primary_release_date"
    return {
        f"{field_}.gte": f"{year}-01-01",
        f"{field_}.lte": f"{year}-12-31",
        "vote_count.gte": min_votes,
    }


class Ingestor:
    def __init__(self, repo: MovieRepository, client: TMDBClient) -> None:
        self.repo = repo
        self.client = client

    def ingest_tmdb_id(self, tmdb_id: int) -> tuple[int, bool, bool]:
        """Fetch one movie or series (a negative id is a series). Returns (local_id, created, flagged)."""
        if tmdb_id < 0:
            movie = TMDBClient.parse_series(self.client.get_series(tmdb_id))
        else:
            movie = TMDBClient.parse_movie(self.client.get_movie(tmdb_id))
        created = self.repo.find_existing(movie) is None
        local_id = self.repo.upsert(movie)
        reasons = validate_movie(movie)
        if reasons:
            self.repo.flag(local_id, "; ".join(reasons))
        else:
            self.repo.clear_flag(local_id)
        return local_id, created, bool(reasons)

    def ingest_many(self, tmdb_ids: list[int]) -> IngestResult:
        res = IngestResult()
        for tid in tmdb_ids:
            try:
                _, created, flagged = self.ingest_tmdb_id(tid)
            except TMDBError as exc:
                res.errors.append(f"{tid}: {exc}")
                continue
            res.added += created
            res.updated += not created
            res.flagged += flagged
        return res

    def ingest_discover(
        self,
        pages: int,
        start_page: int = 1,
        skip_existing: bool = True,
        progress: Callable[[int, IngestResult], None] | None = None,
        media_type: str = "movie",
        **filters,
    ) -> IngestResult:
        """Import `pages` pages (20 titles each) from TMDB discover (movies, or series with
        media_type="series"). Already-stored titles are skipped, so an interrupted run can simply be started again."""
        res = IngestResult()
        series = media_type == "series"
        for page in range(start_page, start_page + pages):
            try:
                if series:
                    ids = [-r["id"] for r in self.client.discover_series(page, **filters)]  # stored as negative
                else:
                    ids = [r["id"] for r in self.client.discover(page, **filters)]
            except TMDBError as exc:
                res.errors.append(f"discover page {page}: {exc}")
                break
            if not ids:
                break
            if skip_existing:
                known = self.repo.known_tmdb_ids(ids)
                ids = [i for i in ids if i not in known]
            res.merge(self.ingest_many(ids))
            if progress:
                progress(page, res)
        return res

    def ingest_years(
        self,
        from_year: int,
        to_year: int,
        movie_pages: int = 25,
        series_pages: int = 10,
        min_votes: int = 15,
        progress: Callable[[str, int, int, IngestResult], None] | None = None,
    ) -> IngestResult:
        """Import the most-voted movies and series of every year from `from_year` to `to_year`.

        `movie_pages` / `series_pages` are pages of 20 titles per year (0 skips that kind).
        Restartable: titles already stored are skipped.
        """
        if from_year > to_year:
            raise ValueError("from_year must not be after to_year")
        total = IngestResult()
        for year in range(from_year, to_year + 1):
            for kind, pages in (("movie", movie_pages), ("series", series_pages)):
                if pages <= 0:
                    continue
                res = self.ingest_discover(
                    pages, media_type=kind, **year_filters(year, kind, min_votes)
                )
                total.merge(res)
                if progress:
                    progress(kind, year, pages, res)
        return total

    def refresh_details(
        self, progress: Callable[[int, int], None] | None = None, limit: int | None = None
    ) -> IngestResult:
        """Re-fetch movies saved before language / vote counts were stored. Safe to stop and repeat."""
        ids = self.repo.tmdb_ids_missing_details()
        if limit:
            ids = ids[:limit]
        res = IngestResult()
        for n, tid in enumerate(ids, 1):
            try:
                _, _, flagged = self.ingest_tmdb_id(tid)
                res.updated += 1
                res.flagged += flagged
            except TMDBError as exc:
                res.errors.append(f"{tid}: {exc}")
            if progress and (n % 50 == 0 or n == len(ids)):
                progress(n, len(ids))
        return res

    def ingest_popular(self, pages: int = 1) -> IngestResult:
        res = IngestResult()
        for page in range(1, pages + 1):
            try:
                ids = [r["id"] for r in self.client.popular(page)]
            except TMDBError as exc:
                res.errors.append(f"popular page {page}: {exc}")
                break
            res.merge(self.ingest_many(ids))
        return res
