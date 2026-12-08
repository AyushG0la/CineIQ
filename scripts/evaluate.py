"""Offline evaluation on a small hand-labelled set (data/eval_pairs.json).

Compares embedding-only, metadata-only and the hybrid blend, so you can defend your weights with numbers.

PowerShell:
    .\\.venv\\Scripts\\python.exe scripts\\evaluate.py
    $env:CINEIQ_EMBEDDER = "hash"; .\\.venv\\Scripts\\python.exe scripts\\evaluate.py   # offline sanity run
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cineiq import config  # noqa: E402
from cineiq.database.repository import MovieRepository  # noqa: E402
from cineiq.recommender import HybridRecommender, Weights, get_embedder  # noqa: E402
from cineiq.recommender.franchise import franchise_key  # noqa: E402
from cineiq.seed import load_seed  # noqa: E402
from cineiq.services import MovieService  # noqa: E402

MODES = {
    "embedding only": Weights(1, 0, 0, 0, 0, 0),
    "metadata only": Weights(0, 0.4, 0.25, 0.15, 0.15, 0.05),
    "hybrid (default)": Weights(),
}


def evaluate(recommender: HybridRecommender, repo: MovieRepository, pairs: dict[str, list[str]], weights: Weights, dedupe=True):
    by_title = {m.title.lower(): m for m in repo.all_movies()}
    p5, r10, dup, n = 0.0, 0.0, 0.0, 0
    for seed_title, relevant in pairs.items():
        seed = by_title.get(seed_title.lower())
        rel_ids = {by_title[t.lower()].id for t in relevant if t.lower() in by_title}
        if seed is None or not rel_ids or seed.id not in recommender:
            continue
        recs = recommender.recommend(seed.id, k=10, weights=weights, one_per_franchise=dedupe)
        ids = [r.movie.id for r in recs]
        p5 += len(set(ids[:5]) & rel_ids) / 5
        r10 += len(set(ids) & rel_ids) / len(rel_ids)
        keys = [franchise_key(r.movie) for r in recs]
        dup += 1 - len(set(keys)) / max(len(keys), 1)
        n += 1
    return (p5 / n, r10 / n, dup / n, n) if n else (0, 0, 0, 0)


def main() -> None:
    repo = MovieRepository(":memory:")
    load_seed(repo, config.SEED_PATH)
    embedder, notice = get_embedder(config.EMBEDDER_KIND, config.EMBEDDING_MODEL)
    if notice:
        print("WARNING:", notice)
    service = MovieService(repo, embedder)
    service.ensure_embeddings()
    ids, mat = repo.load_embeddings(embedder.name)
    rec = HybridRecommender(repo.get_many(ids), ids, mat)

    pairs = json.loads(config.EVAL_PATH.read_text(encoding="utf-8"))
    print(f"Embedder: {embedder.name}   labelled seeds: {len(pairs)}\n")
    print(f"{'mode':<20}{'P@5':>8}{'Recall@10':>12}{'franchise dup rate':>22}")
    for name, w in MODES.items():
        p5, r10, dup, n = evaluate(rec, repo, pairs, w)
        print(f"{name:<20}{p5:>8.2f}{r10:>12.2f}{dup:>22.2f}")
    p5, r10, dup, n = evaluate(rec, repo, pairs, Weights(), dedupe=False)
    print(f"{'hybrid, no dedupe':<20}{p5:>8.2f}{r10:>12.2f}{dup:>22.2f}")
    print("\nP@5 = share of the top 5 that are labelled relevant. Recall@10 = share of the labelled")
    print("relevant movies found in the top 10. Labels are small and subjective; treat as a sanity check.")


if __name__ == "__main__":
    main()
