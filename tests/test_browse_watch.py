import sqlite3

import pytest

from cineiq import config
from cineiq.database.repository import MovieRepository
from cineiq.seed import backfill_seed_languages, read_seed
from cineiq.services import MovieService, TMDBClient, TMDBError
from conftest import make_movie
from test_tmdb_client import FakeResponse, FakeSession


# ------------------------------------------------------------------ migration
def test_old_database_without_new_columns_is_migrated(tmp_path):
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.execute(
        "CREATE TABLE movies (id INTEGER PRIMARY KEY AUTOINCREMENT, tmdb_id INTEGER UNIQUE, "
        "title TEXT NOT NULL, year INTEGER, overview TEXT NOT NULL DEFAULT '', genres TEXT NOT NULL DEFAULT '[]', "
        "keywords TEXT NOT NULL DEFAULT '[]', cast_names TEXT NOT NULL DEFAULT '[]', director TEXT NOT NULL DEFAULT '', "
        "collection_id INTEGER, collection_name TEXT, vote_average REAL, popularity REAL, poster_path TEXT, "
        "source TEXT NOT NULL DEFAULT 'seed', needs_review INTEGER NOT NULL DEFAULT 0, "
        "review_reason TEXT NOT NULL DEFAULT '', embedding BLOB, embedding_model TEXT)"
    )
    con.execute("INSERT INTO movies (title, year) VALUES ('Old Movie', 1999)")
    con.commit()
    con.close()
    repo = MovieRepository(path)
    m = repo.all_movies()[0]
    assert m.title == "Old Movie" and m.language == "" and m.vote_count is None
    repo.upsert(make_movie("New", 2001, language="hi", vote_count=500))
    assert repo.browse(languages=["hi"])[1] == 1


def test_language_survives_reupsert_with_missing_value(repo):
    repo.upsert(make_movie("A", 2000, language="hi", vote_count=90))
    repo.upsert(make_movie("A", 2000))  # partial record: must not erase what we know
    m = repo.all_movies()[0]
    assert m.language == "hi" and m.vote_count == 90


def test_seed_language_backfill_is_idempotent(repo):
    for m in read_seed(config.SEED_PATH):
        m.language = ""
        repo.upsert(m)
    assert backfill_seed_languages(repo, config.SEED_PATH) > 100
    assert backfill_seed_languages(repo, config.SEED_PATH) == 0
    langs = repo.language_counts()
    assert langs["hi"] >= 10 and langs["en"] > 50 and langs["ko"] == 3


# ---------------------------------------------------------------------- browse
def test_browse_genre_any_vs_all(seeded_repo):
    any_, n_any = seeded_repo.browse(genres=["Comedy", "Horror"], limit=500)
    all_, n_all = seeded_repo.browse(genres=["Comedy", "Horror"], match_all=True, limit=500)
    assert n_any > n_all
    assert all({"Comedy", "Horror"} & set(m.genres) for m in any_)
    assert all({"Comedy", "Horror"} <= set(m.genres) for m in all_)


def test_browse_language_year_and_paging(seeded_repo):
    hindi, total = seeded_repo.browse(languages=["hi"], limit=3, offset=0)
    assert total >= 10 and len(hindi) == 3
    rest, _ = seeded_repo.browse(languages=["hi"], limit=500, offset=3)
    assert not ({m.id for m in hindi} & {m.id for m in rest})
    recent, _ = seeded_repo.browse(year_min=2015, limit=500)
    assert recent and all(m.year >= 2015 for m in recent)
    old, _ = seeded_repo.browse(year_max=1960, limit=500)
    assert old and all(m.year <= 1960 for m in old)


@pytest.mark.parametrize("sort", ["popularity", "rating", "newest", "oldest", "title", "bogus"])
def test_browse_sorts_do_not_crash(seeded_repo, sort):
    assert seeded_repo.browse(sort=sort, limit=5)[0]


def test_browse_newest_oldest_and_rating_needs_enough_votes(repo):
    repo.upsert(make_movie("Old", 1950, vote_average=7.0, vote_count=500))
    repo.upsert(make_movie("New", 2020, vote_average=6.0, vote_count=500))
    repo.upsert(make_movie("Fluke", 2010, vote_average=9.9, vote_count=3))
    assert [m.title for m in repo.browse(sort="newest")[0]] == ["New", "Fluke", "Old"]
    assert [m.title for m in repo.browse(sort="oldest")[0]][0] == "Old"
    assert [m.title for m in repo.browse(sort="rating")[0]] == ["Old", "New"]  # 3-vote 9.9 excluded


def test_browse_is_safe_against_injection_in_genre_names(seeded_repo):
    assert seeded_repo.browse(genres=["'; DROP TABLE movies; --"])[1] == 0
    assert seeded_repo.count() > 0


def test_genre_counts_sorted_by_size(seeded_repo):
    counts = seeded_repo.genre_counts()
    assert list(counts.values()) == sorted(counts.values(), reverse=True)
    assert counts["Drama"] > 10


# ------------------------------------------------------------- watch providers
WATCH_RAW = {
    "IN": {
        "link": "https://www.themoviedb.org/movie/1/watch?locale=IN",
        "flatrate": [
            {"provider_name": "Netflix", "logo_path": "/n.jpg", "display_priority": 2},
            {"provider_name": "Prime Video", "logo_path": "/p.jpg", "display_priority": 1},
        ],
        "rent": [{"provider_name": "Apple TV", "display_priority": 5}],
        "ads": [{"provider_name": "MX Player", "display_priority": 1}],
    },
    "US": {"buy": [{"provider_name": "Vudu"}]},
}


def test_parse_watch_providers_groups_and_orders():
    info = TMDBClient.parse_watch_providers(WATCH_RAW, "in")
    assert info.region == "IN" and info.available
    assert [p.name for p in info.stream] == ["Prime Video", "Netflix"]  # by display priority
    assert [p.name for p in info.free] == ["MX Player"] and [p.name for p in info.rent] == ["Apple TV"]
    assert info.stream[0].logo_url.endswith("/p.jpg") and info.link.startswith("https://")


def test_parse_watch_providers_missing_region_is_unavailable():
    info = TMDBClient.parse_watch_providers(WATCH_RAW, "JP")
    assert not info.available and info.stream == []


def test_client_get_watch_providers_calls_right_endpoint():
    s = FakeSession([FakeResponse(payload={"results": WATCH_RAW})])
    info = TMDBClient("k" * 32, session=s).get_watch_providers(949, "US")
    assert s.calls[0][0].endswith("/movie/949/watch/providers") and [p.name for p in info.buy] == ["Vudu"]


class WatchStub:
    """Stands in for TMDBClient in service tests."""

    def __init__(self, search_results=None):
        self.provider_calls, self.search_calls = [], []
        self._search = search_results or []

    def get_watch_providers(self, tmdb_id, region="IN"):
        self.provider_calls.append((tmdb_id, region))
        return TMDBClient.parse_watch_providers(WATCH_RAW, region)

    def search_movies(self, query, year=None, page=1):
        self.search_calls.append((query, year))
        return self._search


def test_where_to_watch_requires_tmdb(seeded_service):
    assert seeded_service.where_to_watch(1) is None


def test_where_to_watch_uses_stored_tmdb_id_and_caches(seeded_repo, embedder):
    now = [1000.0]
    mid = seeded_repo.upsert(make_movie("Known", 2001, tmdb_id=555))
    stub = WatchStub()
    svc = MovieService(seeded_repo, embedder, stub, clock=lambda: now[0])
    assert svc.where_to_watch(mid, "IN").available
    svc.where_to_watch(mid, "IN")
    assert stub.provider_calls == [(555, "IN")]  # second call served from cache
    svc.where_to_watch(mid, "US")
    assert len(stub.provider_calls) == 2  # different country = different lookup
    now[0] += 13 * 3600
    svc.where_to_watch(mid, "IN")
    assert len(stub.provider_calls) == 3  # cache expired


def test_where_to_watch_resolves_missing_tmdb_id_by_title_and_year(seeded_repo, embedder):
    dangal = next(m for m in seeded_repo.all_movies() if m.title == "Dangal")
    stub = WatchStub(
        [
            {"id": 1, "title": "Dangal Returns", "release_date": "2016-12-23"},
            {"id": 360814, "title": "Dangal", "release_date": "2016-12-21"},
        ]
    )
    svc = MovieService(seeded_repo, embedder, stub)
    assert svc.where_to_watch(dangal.id, "IN").available
    assert seeded_repo.get(dangal.id).tmdb_id == 360814  # remembered for next time
    assert stub.provider_calls == [(360814, "IN")]


def test_where_to_watch_returns_none_when_no_match(seeded_repo, embedder):
    dangal = next(m for m in seeded_repo.all_movies() if m.title == "Dangal")
    stub = WatchStub([{"id": 9, "title": "Something Else", "release_date": "2016-01-01"}])
    assert MovieService(seeded_repo, embedder, stub).where_to_watch(dangal.id) is None
    assert stub.provider_calls == []


def test_where_to_watch_propagates_tmdb_errors(seeded_repo, embedder):
    class Boom(WatchStub):
        def get_watch_providers(self, tmdb_id, region="IN"):
            raise TMDBError("rate limited")

    mid = seeded_repo.upsert(make_movie("K", 2001, tmdb_id=1))
    with pytest.raises(TMDBError):
        MovieService(seeded_repo, embedder, Boom()).where_to_watch(mid)


def test_set_tmdb_id_refuses_duplicates(repo):
    a = repo.upsert(make_movie("A", 2000, tmdb_id=1))
    b = repo.upsert(make_movie("B", 2001))
    assert repo.set_tmdb_id(b, 1) is False and repo.get(b).tmdb_id is None
    assert repo.set_tmdb_id(b, 2) is True and repo.get(a).tmdb_id == 1


def test_parse_movie_stores_language_and_vote_count():
    from test_tmdb_client import RAW

    m = TMDBClient.parse_movie(dict(RAW, original_language="hi", vote_count=1234))
    assert m.language == "hi" and m.vote_count == 1234
