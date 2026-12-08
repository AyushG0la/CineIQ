import numpy as np
import pytest

from cineiq.database.repository import fts_query
from conftest import make_movie


def test_insert_and_get_roundtrip(repo):
    mid = repo.upsert(make_movie("Heat", 1995, genres=["Crime", "Drama"], cast=["Al Pacino"]))
    m = repo.get(mid)
    assert m.title == "Heat" and m.genres == ["Crime", "Drama"] and m.cast == ["Al Pacino"]
    assert repo.count() == 1


def test_upsert_same_title_year_updates_instead_of_duplicating(repo):
    a = repo.upsert(make_movie("Heat", 1995, overview="first version of the overview text here, long enough"))
    b = repo.upsert(make_movie("heat", 1995, overview="second version of the overview text here, long enough"))
    assert a == b and repo.count() == 1
    assert "second" in repo.get(a).overview


def test_remake_with_different_year_is_a_separate_movie(repo):
    repo.upsert(make_movie("Dune", 1984))
    repo.upsert(make_movie("Dune", 2021))
    assert repo.count() == 2


def test_tmdb_ingest_merges_into_seed_row(repo):
    seed_id = repo.upsert(make_movie("Heat", 1995, source="seed"))
    tmdb_id = repo.upsert(make_movie("Heat", 1995, tmdb_id=949, source="tmdb"))
    assert seed_id == tmdb_id and repo.count() == 1
    assert repo.get(seed_id).tmdb_id == 949


def test_search_prefix_and_case_insensitive(seeded_repo):
    assert "Inception" in [m.title for m in seeded_repo.search("incep")]
    assert "Inception" in [m.title for m in seeded_repo.search("INCEPTION")]


def test_search_ranks_title_match_first(seeded_repo):
    assert seeded_repo.search("Inception")[0].title == "Inception"
    assert seeded_repo.search("Parasite")[0].title == "Parasite"


def test_search_finds_by_director(seeded_repo):
    titles = [m.title for m in seeded_repo.search("Villeneuve")]
    assert {"Arrival", "Dune"} <= set(titles)


@pytest.mark.parametrize("bad", ['"', "AND OR NOT", "title:*", "(", "a' OR 1=1 --", "   ", ""])
def test_search_never_crashes_on_hostile_input(seeded_repo, bad):
    assert isinstance(seeded_repo.search(bad), list)


def test_fts_query_quotes_every_token():
    assert fts_query("spider-man 2") == '"spider"* "man"* "2"*'
    assert fts_query("   ") == ""


def test_fts_index_follows_updates_and_deletes(repo):
    mid = repo.upsert(make_movie("Alpha Movie", 2001))
    assert [m.id for m in repo.search("alpha")] == [mid]
    repo.upsert(make_movie("Alpha Movie", 2001, overview="Now this film is entirely about zeppelins and nothing else."))
    assert [m.id for m in repo.search("zeppelins")] == [mid]
    assert repo.search("nothingmatches") == []
    repo.delete(mid)
    assert repo.search("alpha") == [] and repo.count() == 0


def test_embedding_roundtrip_and_model_filter(repo):
    a = repo.upsert(make_movie("A", 2000))
    b = repo.upsert(make_movie("B", 2001))
    repo.set_embeddings("m1", {a: np.array([1, 0, 0], np.float32), b: np.array([0, 1, 0], np.float32)})
    ids, mat = repo.load_embeddings("m1")
    assert ids == [a, b] and mat.shape == (2, 3) and mat[1, 1] == 1.0
    assert repo.load_embeddings("other")[0] == []
    assert repo.ids_needing_embedding("m1") == []
    assert repo.ids_needing_embedding("other") == [a, b]


def test_text_change_invalidates_embedding_but_poster_change_does_not(repo):
    mid = repo.upsert(make_movie("A", 2000))
    repo.set_embeddings("m", {mid: np.ones(3, np.float32)})
    repo.upsert(make_movie("A", 2000, poster_path="/x.jpg"))
    assert repo.ids_needing_embedding("m") == []
    repo.upsert(make_movie("A", 2000, overview="A completely different overview that changes the meaning."))
    assert repo.ids_needing_embedding("m") == [mid]


def test_review_flags(repo):
    mid = repo.upsert(make_movie("A", 2000))
    repo.flag(mid, "missing poster")
    q = repo.review_queue()
    assert [m.id for m in q] == [mid] and q[0].review_reason == "missing poster"
    assert repo.stats()["needs_review"] == 1
    repo.clear_flag(mid)
    assert repo.review_queue() == []


def test_find_duplicates_groups_near_identical_titles(repo):
    repo.upsert(make_movie("The Matrix", 1999, tmdb_id=1))
    repo.upsert(make_movie("The Matrix!", 1999, tmdb_id=2))
    repo.upsert(make_movie("Dune", 1984))
    repo.upsert(make_movie("Dune", 2021))
    groups = repo.find_duplicates()
    assert len(groups) == 1 and {m.title for m in groups[0]} == {"The Matrix", "The Matrix!"}


def test_get_many_preserves_requested_order(repo):
    ids = [repo.upsert(make_movie(t, 2000)) for t in "ABC"]
    assert [m.title for m in repo.get_many(ids[::-1])] == ["C", "B", "A"]
