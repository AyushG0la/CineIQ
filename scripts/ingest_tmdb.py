"""Import movies (with posters) from TMDB into the local database.

Easiest way on Windows:   .\\ingest.ps1
Direct use (PowerShell):
    $env:TMDB_API_KEY = "your-key"
    .\\.venv\\Scripts\\python.exe scripts\\ingest_tmdb.py --hollywood 100 --bollywood 50
    .\\.venv\\Scripts\\python.exe scripts\\ingest_tmdb.py --titles "Dangal" "Drishyam"

--hollywood N   N pages (20 movies each) of English-language movies, most-voted first
--bollywood N   N pages of Hindi-language movies, most-voted first
Safe to stop (Ctrl+C) and run again: movies already stored are skipped.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cineiq import config  # noqa: E402
from cineiq.database.repository import MovieRepository  # noqa: E402
from cineiq.recommender import get_embedder  # noqa: E402
from cineiq.seed import load_seed  # noqa: E402
from cineiq.services import MovieService, TMDBClient  # noqa: E402
from cineiq.services.ingestion import Ingestor  # noqa: E402

TMDB_MAX_PAGES = 500  # TMDB refuses anything beyond page 500 per query


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hollywood", type=int, default=0, help="pages of English-language movies")
    ap.add_argument("--bollywood", type=int, default=0, help="pages of Hindi-language movies")
    ap.add_argument("--min-votes", type=int, default=50, help="skip movies with fewer TMDB votes (default 50)")
    ap.add_argument("--refresh", action="store_true",
                    help="fill in language / vote counts for movies imported by an older version")
    ap.add_argument("--popular-pages", type=int, default=0, help="pages of TMDB's 'popular' list")
    ap.add_argument("--titles", nargs="*", default=[], help="search TMDB for each title and import the best match")
    args = ap.parse_args()

    key = os.environ.get("TMDB_API_KEY")
    if not key:
        print("Set TMDB_API_KEY first:  $env:TMDB_API_KEY = 'your-key'   (or just run .\\ingest.ps1)")
        return 1

    repo = MovieRepository(config.DB_PATH)
    if repo.count() == 0:
        print(f"Loaded {load_seed(repo, config.SEED_PATH)} starter movies.")
    client = TMDBClient(key, min_interval=0.03)  # ~30 requests/second, under TMDB's limit
    ingestor = Ingestor(repo, client)

    def report(label: str):
        def _progress(page, res):
            print(f"  {label} page {page}: +{res.added} new, {res.updated} updated, "
                  f"{res.flagged} flagged, {len(res.errors)} errors", flush=True)
        return _progress

    if args.refresh:
        todo = len(repo.tmdb_ids_missing_details())
        print(f"Refreshing {todo} movies that are missing language / vote data...")
        res = ingestor.refresh_details(progress=lambda d, t: print(f"  refreshed {d}/{t}", flush=True))
        print(f"  done: {res.updated} updated, {len(res.errors)} errors")
        for e in res.errors[:5]:
            print("   error:", e)

    for label, pages, lang in (("hollywood", args.hollywood, "en"), ("bollywood", args.bollywood, "hi")):
        if not pages:
            continue
        pages = min(pages, TMDB_MAX_PAGES)
        print(f"Importing up to {pages * 20} {label} movies (language={lang})...")
        res = ingestor.ingest_discover(
            pages, progress=report(label), with_original_language=lang, **{"vote_count.gte": args.min_votes}
        )
        for e in res.errors[:5]:
            print("   error:", e)

    if args.popular_pages:
        res = ingestor.ingest_popular(args.popular_pages)
        print(f"popular: +{res.added} new, {res.updated} updated, {res.flagged} flagged, {len(res.errors)} errors")

    embedder, notice = get_embedder(config.EMBEDDER_KIND, config.EMBEDDING_MODEL)
    if notice:
        print("WARNING:", notice)
    service = MovieService(repo, embedder, client)

    for title in args.titles:
        cands = service.search_tmdb(title)
        if not cands:
            print(f"'{title}': no TMDB match")
            continue
        ingestor.ingest_tmdb_id(cands[0].tmdb_id)
        print(f"'{title}': imported {cands[0].label}")

    removed = repo.remove_seed_duplicates()
    if removed:
        print(f"Removed {removed} starter-catalog duplicates now covered by TMDB data.")

    print("Building embeddings (this is the slow part on a CPU)...")
    n = service.ensure_embeddings(progress=lambda d, t: print(f"  embedded {d}/{t}", flush=True) if d % 640 == 0 or d == t else None)
    s = repo.stats()
    print(f"\nDone. Embedded {n} new movies. Catalog: {s['total']} movies, {s['missing_poster']} without posters, "
          f"{s['needs_review']} flagged for review.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
