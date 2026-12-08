"""Text -> vector. Every embedder returns L2-normalized float32 rows, so a dot product is cosine similarity."""
from __future__ import annotations

import re
import zlib
from typing import Protocol, Sequence

import numpy as np

_STOPWORDS = frozenset(
    "a an and are as at be by for from has have he her his in is it its of on or she that the their "
    "them they this to was were who will with after into over when while about out up one two".split()
)


class Embedder(Protocol):
    name: str

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


def _l2(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (mat / norms).astype(np.float32)


class HashingEmbedder:
    """Offline bag-of-words embedder using the hashing trick.

    NOT semantic: it only knows exact words. It exists so the app and the test
    suite run without downloading a model, and as a fallback if the download fails.
    """

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim
        self.name = f"hashing-{dim}"

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            counts: dict[str, int] = {}
            for tok in re.findall(r"[a-z0-9]+", text.lower()):
                if tok not in _STOPWORDS and len(tok) > 1:
                    counts[tok] = counts.get(tok, 0) + 1
            for tok, c in counts.items():
                h = zlib.crc32(tok.encode("utf-8"))
                sign = 1.0 if (h >> 31) & 1 else -1.0
                out[row, h % self.dim] += sign * (1.0 + np.log(c))
        return _l2(out)


class SentenceTransformerEmbedder:
    """Real semantic embeddings (default: all-MiniLM-L6-v2, 384 dimensions)."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        from sentence_transformers import SentenceTransformer  # heavy import, so done lazily

        self.name = model_name
        self._model = SentenceTransformer(model_name)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vecs = self._model.encode(
            list(texts), batch_size=32, show_progress_bar=False, convert_to_numpy=True
        )
        return _l2(np.asarray(vecs, dtype=np.float32))


def get_embedder(kind: str = "sbert", model_name: str = "all-MiniLM-L6-v2") -> tuple[Embedder, str | None]:
    """Return (embedder, notice). `notice` is set when we had to fall back."""
    if kind == "hash":
        return HashingEmbedder(), None
    try:
        return SentenceTransformerEmbedder(model_name), None
    except Exception as exc:  # missing package, no network, out of memory...
        return HashingEmbedder(), (
            f"Could not load '{model_name}' ({type(exc).__name__}); using the offline "
            "hashing fallback, so recommendations are keyword-based, not semantic."
        )
