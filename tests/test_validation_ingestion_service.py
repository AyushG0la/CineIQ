import pytest

from cineiq.services import Ingestor, MovieService, TMDBClient, TMDBError, validate_movie
from conftest import make_movie
from test_tmdb_client import RAW


class StubClient:
    """Stands in for TMDBClient; returns canned payloads, records calls."""

    def __init__(self, details=None, search=None, popular=None, fail_ids=(), discover_pages=None):
        self.details = details or {}
        self._search, self._popular, self.fail_ids = search or [], popular or [], set(fail_ids)
        self._discover = discover_pages or {}
        self.discover_calls, self.get_calls = [], []

    def discover(self, page=1, **filters):
        self.discover_calls.append((page, filters))
        return self._discover.get(page, [])

    def get_movie(self, tid):
        self.get_calls.append(tid)
        if tid in self.fail_ids:
            raise TMDBError(f"boom {tid}")
        return self.details[tid]

    def search_movies(self, query, year=None, page=1):
        return self._search

    def popular(self, page=1):
        return self._popular if page == 1 else []


# -------------------------------------------------------------- validation
def test_clean_movie_passes():
    assert validate_movie(make_movie()) == []


@pytest.mark.parametrize(
    "kwargs,fragment",
    [
        ({"overview": ""}, "missing overview"),
        ({"overview": "Too short."}, "too short"),
        ({"genres": []}, "no genres"),
        ({"director": ""}, "no director"),
        ({"year": None}, "missing release year"),
        ({"year": 1500}, "implausible"),
    ],
)
def test_validation_rules(kwargs, fragment):
    assert any(fragment in r for r in validate_movie(make_movie(**kwargs)))


def test_poster_only_required_for_tmdb_source():
    assert validate_movie(make_movie(source="seed")) == []
    assert "no poster" in validate_movie(make_movie(source="tmdb"))


# --------------------------------------------------------------- ingestion
def test_ingest_adds_then_updates(repo):
    ing = Ingestor(repo, StubClient(details={27205: RAW}))
    _, created, flagged = ing.ingest_tmdb_id(27205)
    assert created and not flagged
    _, created, _ = ing.ingest_tmdb_id(27205)
    assert not created and repo.count() == 1


def test_ingest_flags_bad_records(repo):
    bad = dict(RAW, overview="", poster_path=None)
    Ingestor(repo, StubClient(details={27205: bad})).ingest_tmdb_id(27205)
    q = repo.review_queue()
    assert len(q) == 1 and "missing overview" in q[0].review_reason and "no poster" in q[0].review_reason


def test_ingest_many_collects_errors_without_stopping(repo):
    other = dict(RAW, id=2, title="Second")
    ing = Ingestor(repo, StubClient(details={27205: RAW, 2: other}, fail_ids={3}))
    res = ing.ingest_many([27205, 3, 2])
    assert (res.added, len(res.errors)) == (2, 1) and "boom 3" in res.errors[0]


def test_ingest_popular_walks_pages(repo):
    ing = Ingestor(repo, StubClient(details={27205: RAW}, popular=[{"id": 27205}]))
    assert ing.ingest_popular(pages=2).added == 1


def _details(*ids):
    return {i: dict(RAW, id=i, title=f"Movie {i}") for i in ids}


def test_discover_ingest_passes_filters_and_walks_pages(repo):
    stub = StubClient(details=_details(1, 2, 3), discover_pages={1: [{"id": 1}, {"id": 2}], 2: [{"id": 3}]})
    res = Ingestor(repo, stub).ingest_discover(5, with_original_language="hi")
    assert res.added == 3 and repo.count() == 3
    assert stub.discover_calls[0] == (1, {"with_original_language": "hi"})
    assert len(stub.discover_calls) == 3  # page 3 came back empty, so it stopped there


def test_discover_ingest_is_resumable_and_skips_known_movies(repo):
    stub = StubClient(details=_details(1, 2, 3), discover_pages={1: [{"id": 1}, {"id": 2}, {"id": 3}]})
    Ingestor(repo, stub).ingest_discover(1)
    stub.get_calls.clear()
    res = Ingestor(repo, stub).ingest_discover(1)
    assert stub.get_calls == [] and res.added == 0  # no detail requests the second time


def test_discover_reports_progress_and_survives_a_bad_movie(repo):
    seen = []
    stub = StubClient(details=_details(1, 2), fail_ids={2}, discover_pages={1: [{"id": 1}, {"id": 2}]})
    res = Ingestor(repo, stub).ingest_discover(1, progress=lambda page, r: seen.append(page))
    assert seen == [1] and res.added == 1 and len(res.errors) == 1


def test_refresh_fills_language_and_vote_count_for_old_rows(repo):
    old = make_movie("Movie 1", 2010, tmdb_id=1, source="tmdb", poster_path="/p.jpg")
    repo.upsert(old)
    assert repo.tmdb_ids_missing_details() == [1]
    stub = StubClient(details={1: dict(RAW, id=1, title="Movie 1", release_date="2010-01-01",
                                        original_language="hi", vote_count=321)})
    seen = []
    res = Ingestor(repo, stub).refresh_details(progress=lambda d, t: seen.append((d, t)))
    assert res.updated == 1 and seen == [(1, 1)]
    m = repo.all_movies()[0]
    assert m.language == "hi" and m.vote_count == 321 and repo.tmdb_ids_missing_details() == []
    assert repo.count() == 1  # updated in place, not duplicated


def test_refresh_continues_past_failures(repo):
    for i in (1, 2):
        repo.upsert(make_movie(f"M{i}", 2000 + i, tmdb_id=i, source="tmdb"))
    stub = StubClient(details={2: dict(RAW, id=2, title="M2", release_date="2002-01-01",
                                        original_language="en", vote_count=9)}, fail_ids={1})
    res = Ingestor(repo, stub).refresh_details()
    assert res.updated == 1 and len(res.errors) == 1


def test_discover_stops_on_listing_error(repo):
    class Boom(StubClient):
        def discover(self, page=1, **f):
            raise TMDBError("down")

    res = Ingestor(repo, Boom()).ingest_discover(3)
    assert res.added == 0 and "discover page 1" in res.errors[0]


def test_tmdb_import_replaces_misnamed_seed_duplicate(repo):
    repo.upsert(make_movie("Spider-Man Into the Spider-Verse", 2018, source="seed"))
    repo.upsert(make_movie("Spider-Man: Into the Spider-Verse", 2018, tmdb_id=324857, source="tmdb"))
    assert repo.count() == 2
    assert repo.remove_seed_duplicates() == 1
    assert [m.source for m in repo.all_movies()] == ["tmdb"]


def test_seed_only_catalog_is_untouched_by_duplicate_cleanup(seeded_repo):
    n = seeded_repo.count()
    assert seeded_repo.remove_seed_duplicates() == 0 and seeded_repo.count() == n


def test_ensure_embeddings_reports_progress(seeded_repo, embedder):
    seen = []
    MovieService(seeded_repo, embedder).ensure_embeddings(batch_size=50, progress=lambda d, t: seen.append((d, t)))
    assert seen[-1][0] == seen[-1][1] == seeded_repo.count()


# ----------------------------------------------------------------- service
def test_ensure_embeddings_is_incremental(seeded_repo, embedder):
    svc = MovieService(seeded_repo, embedder)
    n = seeded_repo.count()
    assert svc.ensure_embeddings() == n
    assert svc.ensure_embeddings() == 0


def test_service_recommends_after_embedding(seeded_service):
    seed = seeded_service.search("Spirited Away")[0]
    recs = seeded_service.recommend(seed.id, k=5)
    assert len(recs) == 5 and all(r.movie.id != seed.id for r in recs)


def test_search_tmdb_disambiguation_order_and_local_flag(seeded_repo, embedder):
    results = [
        {"id": 1, "title": "Joker: Folie à Deux", "release_date": "2024-10-01", "popularity": 90},
        {"id": 2, "title": "Joker", "release_date": "2019-10-02", "popularity": 50},
        {"id": 3, "title": "Joker", "release_date": "1960-01-01", "popularity": 2},
    ]
    svc = MovieService(seeded_repo, embedder, StubClient(search=results))
    cands = svc.search_tmdb("joker")
    assert [c.tmdb_id for c in cands] == [2, 3, 1]  # exact title matches first, then by popularity
    assert cands[0].already_local is True  # Joker (2019) is in the seed catalog
    assert cands[1].already_local is False


def test_add_from_tmdb_ingests_embeds_and_is_recommendable(seeded_repo, embedder):
    raw = dict(RAW, id=777, title="Brand New Film", release_date="2024-01-01", belongs_to_collection=None)
    svc = MovieService(seeded_repo, embedder, StubClient(details={777: raw}))
    svc.ensure_embeddings()
    before = seeded_repo.count()
    movie = svc.add_from_tmdb(777)
    assert seeded_repo.count() == before + 1
    assert svc.recommend(movie.id, k=3)


def test_add_from_tmdb_without_client_raises(repo, embedder):
    with pytest.raises(TMDBError):
        MovieService(repo, embedder).add_from_tmdb(1)
