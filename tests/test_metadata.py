import pytest

from cineiq.recommender.metadata import (
    MovieFeatures,
    jaccard,
    metadata_breakdown,
    overlap_coefficient,
    year_closeness,
)
from conftest import make_movie


def test_jaccard_basic():
    assert jaccard({"a", "b"}, {"b", "c"}) == pytest.approx(1 / 3)


def test_jaccard_identical_and_disjoint():
    assert jaccard({"a"}, {"a"}) == 1.0
    assert jaccard({"a"}, {"b"}) == 0.0


def test_jaccard_empty_is_zero():
    assert jaccard(set(), {"a"}) == 0.0
    assert jaccard(set(), set()) == 0.0


def test_overlap_coefficient_uses_smaller_set():
    assert overlap_coefficient({"a", "b", "c", "d"}, {"a", "b"}) == 1.0
    assert overlap_coefficient({"a", "b"}, {"c"}) == 0.0
    assert overlap_coefficient(set(), {"a"}) == 0.0


@pytest.mark.parametrize(
    "y1,y2,expected",
    [(2000, 2000, 1.0), (2000, 2015, 0.5), (1950, 2020, 0.0), (None, 2000, 0.0), (2000, None, 0.0)],
)
def test_year_closeness(y1, y2, expected):
    assert year_closeness(y1, y2) == pytest.approx(expected)


def test_features_normalize_case_and_whitespace():
    m = make_movie(genres=[" Action ", "SCI-FI"], cast=["Tom  "], director="A, B")
    f = MovieFeatures.from_movie(m)
    assert f.genres == {"action", "sci-fi"}
    assert f.directors == {"a", "b"}


def test_breakdown_values_are_all_between_0_and_1():
    a = MovieFeatures.from_movie(make_movie(genres=["Action", "Drama"], director="X"))
    b = MovieFeatures.from_movie(make_movie(genres=["Drama"], director="X", year=2010))
    parts = metadata_breakdown(a, b)
    assert set(parts) == {"genre", "director", "cast", "keyword", "year"}
    assert all(0.0 <= v <= 1.0 for v in parts.values())
    assert parts["director"] == 1.0
    assert parts["genre"] == pytest.approx(0.5)


def test_shared_co_director_counts_as_match():
    a = MovieFeatures.from_movie(make_movie(director="Lana Wachowski, Lilly Wachowski"))
    b = MovieFeatures.from_movie(make_movie(director="Lilly Wachowski"))
    assert metadata_breakdown(a, b)["director"] == 1.0
