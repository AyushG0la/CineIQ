from __future__ import annotations

from dataclasses import asdict, dataclass

COMPONENTS = ("embedding", "genre", "director", "cast", "keyword", "year")


@dataclass(frozen=True)
class Weights:
    """Importance of each signal. They are normalized to sum to 1 before scoring."""

    embedding: float = 0.55  # plot / theme similarity (Sentence-Transformers)
    genre: float = 0.15
    director: float = 0.10
    cast: float = 0.08
    keyword: float = 0.08
    year: float = 0.04

    def as_dict(self) -> dict[str, float]:
        return asdict(self)

    def normalized(self) -> "Weights":
        total = sum(self.as_dict().values())
        if total <= 0 or any(v < 0 for v in self.as_dict().values()):
            raise ValueError("Weights must be non-negative and sum to more than zero.")
        return Weights(**{k: v / total for k, v in self.as_dict().items()})
