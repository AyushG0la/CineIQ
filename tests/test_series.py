"""TV series support and the year-range import."""
import pytest

from cineiq.services import Ingestor, TMDBClient
from cineiq.services.ingestion import year_filters
from conftest import make_movie

RAW_TV = {
    "id": 1396, "name": "Breaking Bad", "first_air_date": "2008-01-20",
    "overview": "A chemistry teacher turns to making drugs after a cancer diagnosis, building an empire.",
    "genres": [{"id": 1, "name": "Drama"}, {"id": 2, "name": "Action & Adventure"}],
    "created_by": [{"name": "Vince Gilligan"}],
    "aggregate_credits": {"cast": [{"name": "Bryan Cranston", "order": 0}, {"name": "Aaron Paul", "order": 1}]},
    "keywords": {"results": [{"name": "drug dealer"}]},
    "original_language": "en", "number_of_seasons": 5, "number_of_episodes": 62,
    "vote_average": 8.9, "vote_count": 12000, "popularity": 90.0, "poster_path": "/bb.jpg",
}


def test_parse_series_fields():
    m = TMDBClient.parse_series(RAW_TV)
    assert (m.media_type, m.title, m.year) == ("series", "Breaking Bad", 2008)
    assert m.tmdb_id == -1396 and m.api_id == 1396       # stored negated, API id is the absolute value
    assert m.director == "Vince Gilligan"                 # creator
    assert (m.seasons, m.episodes) == (5, 62)
    assert "Action" in m.genres and "Adventure" in m.genres  # "Action & Adventure" is split
    assert m.keywords == ["drug dealer"]


def test_movie_and_series_with_same_title_year_coexist(repo):
    a = repo.upsert(make_movie("Fargo", 2014))
    b = repo.upsert(make_movie("Fargo", 2014, media_type="series"))
    assert a != b
    assert repo.count_by_type() == {"movie": 1, "series": 1}


def test_browse_filters_by_media_type(repo):
    repo.upsert(make_movie("A Film", 2021))
    repo.upsert(make_movie("A Show", 2021, media_type="series", seasons=2))
    rows, total = repo.browse(media_type="series")
    assert [m.title for m in rows] == ["A Show"] and total == 1


def test_seed_series_loaded(seeded_service):
    assert seeded_service.repo.count_by_type().get("series", 0) >= 30


# ------------------------------------------------------ year-range import
def test_year_filters_for_movies_and_series():
    mv = year_filters(2023, "movie", 15)
    tv = year_filters(2023, "series", 15)
    assert mv["primary_release_date.gte"] == "2023-01-01" and mv["primary_release_date.lte"] == "2023-12-31"
    assert tv["first_air_date.gte"] == "2023-01-01" and tv["first_air_date.lte"] == "2023-12-31"
    assert mv["vote_count.gte"] == tv["vote_count.gte"] == 15


class YearStub:
    def __init__(self):
        self.calls = []

    def discover(self, page=1, **f):
        self.calls.append(("movie", page, f))
        return []

    def discover_series(self, page=1, **f):
        self.calls.append(("series", page, f))
        return []


def test_ingest_years_queries_every_year_and_kind(repo):
    stub, seen = YearStub(), []
    Ingestor(repo, stub).ingest_years(2020, 2022, movie_pages=1, series_pages=1,
                                      progress=lambda kind, y, p, r: seen.append((kind, y)))
    assert seen == [(k, y) for y in (2020, 2021, 2022) for k in ("movie", "series")]
    years = {(k, f.get("primary_release_date.gte") or f.get("first_air_date.gte")) for k, _, f in stub.calls}
    assert ("series", "2022-01-01") in years and ("movie", "2020-01-01") in years


def test_ingest_years_zero_pages_skips_kind(repo):
    stub = YearStub()
    Ingestor(repo, stub).ingest_years(2024, 2024, movie_pages=0, series_pages=1)
    assert {k for k, _, _ in stub.calls} == {"series"}


def test_ingest_years_rejects_backwards_range(repo):
    with pytest.raises(ValueError):
        Ingestor(repo, YearStub()).ingest_years(2026, 2020)
