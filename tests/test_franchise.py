import pytest

from cineiq.recommender.franchise import apply_franchise_rules, franchise_key, title_stem
from conftest import make_movie


@pytest.mark.parametrize(
    "title,stem",
    [
        ("Terminator 2: Judgment Day", "terminator"),
        ("Dune: Part Two", "dune"),
        ("John Wick: Chapter 2", "john wick"),
        ("Iron Man", "iron man"),
        ("Rocky II", "rocky"),
        ("Blade Runner 2049", "blade runner 2049"),  # a 4-digit year-like number is not a sequel number
        ("Toy Story 3", "toy story"),
    ],
)
def test_title_stem(title, stem):
    assert title_stem(title) == stem


def test_key_prefers_collection_id_then_name_then_title():
    assert franchise_key(make_movie(collection_id=10, collection_name="X")) == "tmdb:10"
    assert franchise_key(make_movie(collection_name="The Matrix Collection")) == "name:the matrix collection"
    assert franchise_key(make_movie(title="Toy Story 2")) == "title:toy story"


def _items():
    m = lambda t, c=None: make_movie(title=t, collection_name=c)
    return [m("Matrix 2", "Matrix"), m("Matrix 3", "Matrix"), m("Heat"), m("Alien", "Alien"), m("Aliens", "Alien")]


def test_one_per_franchise_keeps_best_ranked():
    out = apply_franchise_rules(_items(), make_movie(title="Other"), lambda x: x)
    assert [x.title for x in out] == ["Matrix 2", "Heat", "Alien"]


def test_seed_franchise_is_excluded():
    seed = make_movie(title="Matrix 1", collection_name="Matrix")
    out = apply_franchise_rules(_items(), seed, lambda x: x)
    assert [x.title for x in out] == ["Heat", "Alien"]


def test_dedupe_can_be_turned_off():
    out = apply_franchise_rules(_items(), make_movie(title="Other"), lambda x: x, one_per_franchise=False)
    assert len(out) == 5
