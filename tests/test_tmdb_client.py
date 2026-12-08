import pytest
import requests

from cineiq.services import TMDBClient, TMDBError


class FakeResponse:
    def __init__(self, status=200, payload=None, headers=None):
        self.status_code, self._payload, self.headers = status, payload or {}, headers or {}

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append((url, dict(params or {}), dict(headers or {})))
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def client(responses, **kw):
    sleeps = []
    c = TMDBClient("k" * 32, session=FakeSession(responses), sleep=sleeps.append, **kw)
    return c, sleeps


def test_requires_key():
    with pytest.raises(TMDBError):
        TMDBClient("")


def test_short_key_uses_query_param_long_token_uses_bearer():
    c, _ = client([FakeResponse(payload={"results": []})])
    c.search_movies("x")
    _, params, headers = c._session.calls[0]
    assert params["api_key"] == "k" * 32 and "Authorization" not in headers

    s = FakeSession([FakeResponse(payload={"results": []})])
    TMDBClient("e" * 120, session=s).search_movies("x")
    _, params, headers = s.calls[0]
    assert "api_key" not in params and headers["Authorization"].startswith("Bearer ")


def test_retries_on_429_honouring_retry_after():
    c, sleeps = client([FakeResponse(429, headers={"Retry-After": "2"}), FakeResponse(payload={"results": [{"id": 1}]})])
    assert c.search_movies("x") == [{"id": 1}]
    assert sleeps == [2.0]


def test_retries_5xx_with_exponential_backoff_then_succeeds():
    c, sleeps = client([FakeResponse(503), FakeResponse(500), FakeResponse(payload={"results": []})], backoff=1.0)
    assert c.search_movies("x") == []
    assert sleeps == [1.0, 2.0]


def test_gives_up_after_max_retries():
    c, _ = client([FakeResponse(500)] * 4, max_retries=3)
    with pytest.raises(TMDBError, match="4 attempts"):
        c.search_movies("x")


def test_network_errors_are_retried():
    c, _ = client([requests.ConnectionError("boom"), FakeResponse(payload={"results": []})])
    assert c.search_movies("x") == []


def test_401_and_404_fail_fast_without_retry():
    c, sleeps = client([FakeResponse(401)])
    with pytest.raises(TMDBError, match="401"):
        c.get_movie(1)
    assert sleeps == []
    c, _ = client([FakeResponse(404)])
    with pytest.raises(TMDBError, match="not found"):
        c.get_movie(1)


def test_discover_sends_filters_and_defaults_to_most_voted():
    c, _ = client([FakeResponse(payload={"results": [{"id": 9}]})])
    out = c.discover(3, with_original_language="hi", **{"vote_count.gte": 50})
    _, params, _ = c._session.calls[0]
    assert out == [{"id": 9}]
    assert params["page"] == 3 and params["sort_by"] == "vote_count.desc"
    assert params["with_original_language"] == "hi" and params["vote_count.gte"] == 50


def test_min_interval_throttles_consecutive_calls():
    sleeps = []
    s = FakeSession([FakeResponse(payload={"results": []})] * 3)
    c = TMDBClient("k" * 32, session=s, sleep=sleeps.append, min_interval=0.5)
    for _ in range(3):
        c.search_movies("x")
    assert len(sleeps) == 2 and all(0 < d <= 0.5 for d in sleeps)  # first call is free


def test_no_throttle_by_default():
    c, sleeps = client([FakeResponse(payload={"results": []})] * 2)
    c.search_movies("x")
    c.search_movies("x")
    assert sleeps == []


RAW = {
    "id": 27205,
    "title": "Inception",
    "release_date": "2010-07-15",
    "overview": "A thief who steals corporate secrets through dream-sharing technology.",
    "genres": [{"id": 28, "name": "Action"}, {"id": 878, "name": "Science Fiction"}],
    "poster_path": "/abc.jpg",
    "vote_average": 8.4,
    "popularity": 80.1,
    "belongs_to_collection": {"id": 99, "name": "Some Collection"},
    "credits": {
        "cast": [{"name": "B", "order": 1}, {"name": "A", "order": 0}],
        "crew": [{"name": "Chris", "job": "Director"}, {"name": "Emma", "job": "Producer"}, {"name": "Chris", "job": "Director"}],
    },
    "keywords": {"keywords": [{"name": "dream"}, {"name": "heist"}]},
}


def test_parse_movie_full_payload():
    m = TMDBClient.parse_movie(RAW)
    assert (m.title, m.year, m.tmdb_id, m.source) == ("Inception", 2010, 27205, "tmdb")
    assert m.genres == ["Action", "Science Fiction"]
    assert m.cast == ["A", "B"]  # sorted by billing order
    assert m.director == "Chris"  # producers ignored, duplicates collapsed
    assert m.keywords == ["dream", "heist"]
    assert (m.collection_id, m.collection_name) == (99, "Some Collection")


def test_parse_movie_tolerates_missing_fields():
    m = TMDBClient.parse_movie({"id": 5, "title": "Bare", "release_date": ""})
    assert m.year is None and m.genres == [] and m.director == "" and m.collection_id is None
