import numpy as np

from cineiq.recommender import HashingEmbedder, get_embedder
from cineiq.recommender.text import movie_text
from conftest import make_movie


def test_output_shape_dtype_and_unit_norm():
    vecs = HashingEmbedder(64).encode(["a thief steals dreams", "a shark attacks a beach town"])
    assert vecs.shape == (2, 64)
    assert vecs.dtype == np.float32
    assert np.allclose(np.linalg.norm(vecs, axis=1), 1.0, atol=1e-5)


def test_deterministic():
    e = HashingEmbedder()
    assert np.array_equal(e.encode(["same text"]), e.encode(["same text"]))


def test_related_texts_closer_than_unrelated():
    e = HashingEmbedder()
    a, b, c = e.encode(
        ["a thief steals secrets from dreams", "a thief enters dreams to steal secrets", "a shark terrorizes a beach"]
    )
    assert a @ b > a @ c


def test_empty_text_does_not_crash():
    v = HashingEmbedder().encode([""])
    assert v.shape == (1, 384) and not np.isnan(v).any()


def test_hash_kind_returns_hashing_embedder_without_notice():
    emb, notice = get_embedder("hash")
    assert isinstance(emb, HashingEmbedder) and notice is None


def test_failed_model_load_falls_back_with_notice():
    emb, notice = get_embedder("sbert", "definitely-not-a-real-model-xyz")
    assert isinstance(emb, HashingEmbedder)
    assert notice and "fallback" in notice


def test_movie_text_contains_key_fields():
    t = movie_text(make_movie(title="Heat", year=1995, genres=["Crime"], director="Michael Mann"))
    assert "Heat (1995)" in t and "Crime" in t and "Michael Mann" in t
