"""Import movies and TV series (with posters) from TMDB into the local database.

Easiest way on Windows:   .\\ingest.ps1
Direct use (PowerShell):
    $env:TMDB_API_KEY = "your-key"
    .\\.venv\\Scripts\\python.exe scripts\\ingest_tmdb.py --hollywood 100 --bollywood 50
    .\\.venv\\Scripts\\python.exe scripts\\ingest_tmdb.py --series 10
    .\\.venv\\Scripts\\python.exe scripts\\ingest_tmdb.py --titles "Dangal" "Drishyam"
    .\\.venv\\Scripts\\python.exe scripts\\ingest_tmdb.py --from-year 2020 --to-year 2026

--hollywood N   N pages (20 movies each) of English-language movies, most-voted first
--bollywood N   N pages of Hindi-language movies, most-voted first
--series N      up to N pages (20 each) of TV series for EACH language in SERIES_LANGUAGES
                (English, Hindi, Tamil, Telugu, Malayalam, Korean, Japanese/anime, Spanish, Turkish, German, French)
--from-year / --to-year   import the most-voted movies AND series of every year in that range
                (--year-movie-pages and --year-series-pages say how many pages of 20 per year)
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
SERIES_LANGUAGES = {
    "en": "English (Hollywood)", "hi": "Hindi", "ta": "Tamil", "te": "Telugu", "ml": "Malayalam",
    "ko": "Korean", "ja": "Japanese / anime", "es": "Spanish", "tr": "Turkish", "de": "German", "fr": "French",
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hollywood", type=int, default=0, help="pages of English-language movies")
    ap.add_argument("--bollywood", type=int, default=0, help="pages of Hindi-language movies")
    ap.add_argument("--min-votes", type=int, default=50, help="skip movies with fewer TMDB votes (default 50)")
    ap.add_argument("--series", type=int, default=0,
                    help="pages of TV series per language (English, Hindi, regional Indian, Korean, anime, ...)")
    ap.add_argument("--series-min-votes", type=int, default=20,
                    help="skip series with fewer TMDB votes (default 20)")
    ap.add_argument("--from-year", type=int, default=0, help="first release year to import (e.g. 2020)")
    ap.add_argument("--to-year", type=int, default=0, help="last release year to import (e.g. 2026)")
    ap.add_argument("--year-movie-pages", type=int, default=25, help="pages of 20 movies per year (default 25 = 500)")
    ap.add_argument("--year-series-pages", type=int, default=10, help="pages of 20 series per year (default 10 = 200)")
    ap.add_argument("--year-min-votes", type=int, default=15, help="skip year-range titles with fewer votes (default 15)")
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
        print(f"Refreshing {todo} titles that are missing language / vote data...")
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

    if args.series:
        pages = min(args.series, TMDB_MAX_PAGES)
        for lang, name in SERIES_LANGUAGES.items():
            print(f"Importing up to {pages * 20} {name} series (language={lang})...")
            res = ingestor.ingest_discover(
                pages, progress=report(f"series/{lang}"), media_type="series", with_original_language=lang,
                **{"vote_count.gte": args.series_min_votes},
            )
            for e in res.errors[:5]:
                print("   error:", e)

    if args.from_year or args.to_year:
        lo = args.from_year or args.to_year
        hi = args.to_year or args.from_year
        if lo > hi:
            print("--from-year must not be after --to-year")
            return 1
        print(f"Importing {lo}-{hi}: up to {args.year_movie_pages * 20} movies and "
              f"{args.year_series_pages * 20} series per year...")

        def year_progress(kind, year, pages, res):
            print(f"  {year} {kind}: +{res.added} new, {res.flagged} flagged, {len(res.errors)} errors", flush=True)

        res = ingestor.ingest_years(lo, hi, args.year_movie_pages, args.year_series_pages,
                                    args.year_min_votes, progress=year_progress)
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
        cands = service.search_tmdb(title, "all")  # movies and series; exact title match first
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
    print(f"\nDone. Embedded {n} new titles. Catalog: {s['total']} titles ({s['series']} series), "
          f"{s['missing_poster']} without posters, {s['needs_review']} flagged for review.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
