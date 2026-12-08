import numpy as np
import pytest

from cineiq.database.models import Movie
from cineiq.recommender import HybridRecommender, MovieNotIndexedError, Weights


def _movie(i, title, **kw):
    return Movie(id=i, title=title, year=2000, genres=kw.pop("genres", ["Drama"]), **kw)


def _build(weights=None):
    movies = [
        _movie(1, "Seed", director="A", genres=["Sci-Fi"]),
        _movie(2, "Close Embedding", director="Z", genres=["Comedy"]),
        _movie(3, "Same Director", director="A", genres=["Comedy"]),
        _movie(4, "Far", director="Q", genres=["Western"]),
    ]
    matrix = np.array([[1, 0], [0.99, 0.14], [0.2, 0.98], [-1, 0]], dtype=np.float32)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True)
    return HybridRecommender(movies, [1, 2, 3, 4], matrix, weights)


def test_seed_never_recommends_itself():
    assert 1 not in [r.movie.id for r in _build().recommend(1, k=10)]


def test_embedding_only_ranks_by_cosine():
    recs = _build().recommend(1, weights=Weights(1, 0, 0, 0, 0, 0))
    assert [r.movie.id for r in recs] == [2, 3, 4]


def test_director_weight_can_flip_the_order():
    recs = _build().recommend(1, weights=Weights(0.1, 0, 1, 0, 0, 0))
    assert recs[0].movie.id == 3


def test_scores_are_sorted_and_between_zero_and_one():
    recs = _build().recommend(1)
    scores = [r.score for r in recs]
    assert scores == sorted(scores, reverse=True)
    assert all(0.0 <= s <= 1.0 for s in scores)
    assert all(set(r.breakdown) == {"embedding", "genre", "director", "cast", "keyword", "year"} for r in recs)


def test_k_limits_results():
    assert len(_build().recommend(1, k=2)) == 2


def test_unknown_seed_raises():
    with pytest.raises(MovieNotIndexedError):
        _build().recommend(999)


def test_weights_are_normalized_so_scale_does_not_matter():
    a = _build().recommend(1, weights=Weights(1, 1, 1, 1, 1, 1))
    b = _build().recommend(1, weights=Weights(5, 5, 5, 5, 5, 5))
    assert [r.score for r in a] == pytest.approx([r.score for r in b])


def test_invalid_weights_rejected():
    with pytest.raises(ValueError):
        Weights(0, 0, 0, 0, 0, 0).normalized()
    with pytest.raises(ValueError):
        Weights(-1, 1, 1, 1, 1, 1).normalized()


def test_single_movie_catalog_returns_empty():
    m = [_movie(1, "Only")]
    assert HybridRecommender(m, [1], np.array([[1.0, 0.0]], np.float32)).recommend(1) == []


def test_franchise_dedupe_applies_after_ranking():
    movies = [
        _movie(1, "Seed"),
        _movie(2, "Saga 1", collection_name="Saga"),
        _movie(3, "Saga 2", collection_name="Saga"),
        _movie(4, "Solo"),
    ]
    mat = np.array([[1, 0], [0.9, 0.1], [0.8, 0.2], [0.5, 0.5]], np.float32)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    rec = HybridRecommender(movies, [1, 2, 3, 4], mat)
    assert [r.movie.title for r in rec.recommend(1)] == ["Saga 1", "Solo"]
    assert [r.movie.title for r in rec.recommend(1, one_per_franchise=False)] == ["Saga 1", "Saga 2", "Solo"]


def test_real_catalog_matrix_recommendations(seeded_service):
    seed = seeded_service.search("The Dark Knight")[0]
    recs = seeded_service.recommend(seed.id, k=10)
    titles = [r.movie.title for r in recs]
    assert len(titles) == 10 and "The Dark Knight" not in titles
    assert not any(t.startswith("Batman Begins") or t == "The Dark Knight Rises" for t in titles)  # same franchise hidden
    franchises = [r.movie.collection_name for r in recs if r.movie.collection_name]
    assert len(franchises) == len(set(franchises))
