# CineIQ: movie recommendation platform

A content-based movie recommender. Pick a movie, get similar ones ranked by **plot meaning**
(Sentence-Transformer embeddings) blended with **weighted metadata** (genre, director, cast, themes, year),
with **franchise de-duplication** so you don't just get sequels.

Python · SQLite (FTS5) · Sentence-Transformers · Streamlit · TMDB API

## Features
- Hybrid engine: embedding cosine + Jaccard / overlap / director / year signals, weights adjustable live in the sidebar
- Explainable results: a "Why this?" breakdown for every recommendation
- SQLite storage with FTS5 full-text search (BM25 ranking, prefix matching)
- "Did you mean…" disambiguation when a title has several matches
- TMDB client with retry, exponential backoff and 429 handling
- Separate local **admin dashboard** (password + lockout, never part of the public site): review queue, duplicate finder, TMDB import, embedding rebuild
- **Ask CineIQ**: type things like *"Titanic but not with a sad ending"*, *"feel good Bollywood comedy"* or
  *"mind-bending thriller after 2010"*. Understands reference movies, moods, genres, language, decades and
  things to avoid. Works offline with built-in rules; add an Anthropic key and Claude reads looser wording and
  double-checks suggestions
- **Browse** by mood, genre, language, year and sort order
- **Where to watch**: streaming / free / rent / buy per country (TMDB watch-provider data, supplied by JustWatch)
- Layered code (database / recommender / assistant / services / UI) with 242 automated tests
- Bundled 121-movie starter catalog, so it runs with no API key

## Run locally (PowerShell)

```powershell
cd cineiq
# If scripts are blocked:  Set-ExecutionPolicy -Scope Process Bypass
.\setup.ps1      # creates .venv and installs dependencies (first install is large: PyTorch)
.\test.ps1       # runs the tests
.\run.ps1        # opens http://localhost:8501
```

Optional, before `.\run.ps1`:

```powershell
$env:TMDB_API_KEY   = "your-tmdb-key"      # enables importing movies from TMDB
```

### After updating from an older version: run `.\refresh.ps1` once
Movies imported earlier don't have language / vote data, which Ask CineIQ and Browse need for "Bollywood",
"Hindi" and so on. `.\refresh.ps1` fills it in (one request per movie; safe to stop and re-run). The app shows
a sidebar warning until it's done.

### Turn on the AI assistant (optional)
Ask CineIQ works without it. For smarter understanding of loosely worded requests:
```powershell
$env:ANTHROPIC_API_KEY = "your-key"     # from console.anthropic.com (paid, per use)
.\run.ps1
```
Default model is `claude-haiku-5-5` (small and cheap; override with `ASSISTANT_MODEL`). `AI_DAILY_LIMIT`
(default 200) caps AI calls per 24 h across *all* visitors so a public site can't run up your bill.
Visitors' request text is sent to Anthropic when AI is on.

**What "not with a sad ending" really does.** The database has plots and keywords, not endings. So the filter is
an estimate from plot words (grief, death, tragedy...), genre and similarity to a "tragic story" description, and
with AI on, Claude double-checks the top picks and removes clear misses (it is told to answer "unsure" rather than
guess). It is a strong hint, not a guarantee.

### Add posters and thousands of Hollywood + Bollywood movies (TMDB)
The bundled starter catalog has no posters. Posters and the big catalog come from TMDB:

1. Create a free account at https://www.themoviedb.org, then open **Settings > API** and request a key
   (choose "Developer", personal use). Copy the **API Key** (32 characters).
2. Run:
   ```powershell
   .\ingest.ps1                                   # ~800 Hollywood + ~500 Bollywood, with posters
   .\ingest.ps1 -Hollywood 250 -Bollywood 100     # up to 5,000 + 2,000 (takes much longer)
   .\ingest.ps1 -Hollywood 0 -Bollywood 0 -Series 10                       # TV series in 11 languages
   .\ingest.ps1 -Hollywood 0 -Bollywood 0 -FromYear 2020 -ToYear 2026       # most-voted movies + series of each year
   ```
   The script asks for your key if `$env:TMDB_API_KEY` isn't set.
3. Run `.\run.ps1` again.

Hollywood = English-language movies, Bollywood = Hindi-language movies, most-voted first (TMDB caps one
query at 10,000 movies, and has far more than that including obscure titles, so "every movie" isn't
possible). You can stop with `Ctrl+C` and re-run later: movies already saved are skipped.
Specific titles: `.\.venv\Scripts\python.exe scripts\ingest_tmdb.py --titles "Dangal" "Drishyam"`.

### Evaluate recommendation quality
```powershell
.\.venv\Scripts\python.exe scripts\evaluate.py
```
Prints Precision@5, Recall@10 and franchise-duplicate rate for embedding-only vs metadata-only vs hybrid,
on a small hand-labelled set in `data/eval_pairs.json`. Extend that file with your own judgements.

## Admin dashboard (private, runs only on your PC)
The admin tools are a **separate app** (`admin_app.py`), not a page of the public site, so visitors can never
reach them. Set a password once, then start it whenever you want to curate the catalog:

```powershell
.\set-admin-password.ps1     # generates a strong password, saves it to .streamlit\secrets.toml, shows it once
.\admin.ps1                  # opens http://localhost:8502 (only reachable from this computer)
```
- Keep the generated password in a password manager. Lost it? Run `.\set-admin-password.ps1` again to replace it.
- Or choose your own: `.\set-admin-password.ps1 -Password "at-least-12-characters"`.
- After 5 wrong attempts the login locks for 15 minutes.
- `ADMIN_PASSWORD` lives only in `.streamlit\secrets.toml` (git-ignored). **Never** put it in the Streamlit Cloud
  secrets or commit it; the deployed site has no admin at all.
- Changes you make (deleting a bad movie, importing one) are saved in `data\cineiq.db`. To publish them, commit
  that file (see below).

## Deploy on Streamlit Community Cloud

1. Create an empty GitHub repository (no README), stop the local app, then from the project folder:
   ```powershell
   git init
   git add .
   git add -f data/cineiq.db        # your catalog; git ignores it by default, so without this the site only has 121 movies
   git status                       # CHECK: .streamlit/secrets.toml and .venv must NOT be listed
   git commit -m "CineIQ: initial version"
   git branch -M main
   git remote add origin https://github.com/<your-username>/cineiq.git
   git push -u origin main
   ```
   Safety check before pushing (prints nothing when it's safe):
   ```powershell
   git ls-files | Select-String 'secrets\.toml$'
   ```
   If your database was built with the real embedding model, the deployed site loads it as is. If you want to
   refresh the catalog later: run the app/ingest locally, stop it, `git add -f data/cineiq.db`, commit, push.
2. Go to https://share.streamlit.io, click **Create app**, pick the repo, branch `main`, main file `app.py`.
3. Under **Advanced settings**, choose Python **3.11 or 3.12** and paste secrets (both optional,
   see `.streamlit/secrets.toml.example`):
   ```toml
   TMDB_API_KEY = "..."          # posters + where-to-watch + importing missing titles
   ANTHROPIC_API_KEY = "..."     # only if you want the AI assistant (paid per use)
   ```
   Do **not** add `ADMIN_PASSWORD` here: the admin app isn't deployed.
4. Deploy. The first start downloads the embedding model (~90 MB) and embeds the catalog, so allow a few minutes.

Notes:
- Streamlit Cloud's disk is **ephemeral**: anything the live site writes is lost on reboot, and the site starts from
  the database file in the repository. That is why the catalog is built locally (ingest + admin) and committed.
- Keep API keys only in the Cloud *Secrets* box or your local `.streamlit/secrets.toml`; never in code or commits.
- If your TMDB or Anthropic key was ever pasted into a chat, a file in the repo or a screenshot, treat it as leaked:
  delete it in that service's dashboard and create a new one.
- The site shows TMDB's required credit ("uses the TMDB API but is not endorsed or certified by TMDB") and JustWatch
  attribution in the footer; keep them if you edit the page.
- The free tier has limited memory; `all-MiniLM-L6-v2` is small enough to fit comfortably.
- If the model can't be loaded, the app falls back to a keyword-only hashing embedder and shows a warning in the sidebar.

## Project layout

```
app.py                      public Streamlit site (no admin)
admin_app.py                private admin dashboard (local only, password + lockout)
cineiq/
  database/                 models, schema (FTS5 + triggers + migrations), repository (all SQL)
  recommender/              embeddings, metadata scoring, franchise rules, hybrid engine
  assistant/                vocab (moods, avoid-lists), rule parser, Claude client, search/ranking, usage limiter
  services/                 TMDB client, validation, ingestion, MovieService (orchestration)
  bootstrap.py              shared start-up (secrets, database, embeddings) for both apps
  security.py               constant-time password check + lockout
  seed.py                   loads the starter catalog
scripts/                    ingest_tmdb.py, evaluate.py
tests/                      pytest suite (242 tests)
ingest.ps1                  one-command TMDB import (Hollywood + Bollywood, with posters)
admin.ps1                   start the admin dashboard (localhost:8502)
set-admin-password.ps1      create / replace the admin password
refresh.ps1                 backfill language / vote data for previously imported movies
data/                       seed_movies.txt, eval_pairs.json
```

## How scoring works

```
score = Σ weight × signal        (weights normalized to sum to 1)

embedding  0.55   cosine similarity of plot embeddings, rescaled to 0..1 per query
genre      0.15   Jaccard overlap
director   0.10   1 if any shared director
cast       0.08   overlap coefficient
keyword    0.08   Jaccard overlap
year       0.04   1 - |Δyears| / 30
```

Candidates are then sorted, the seed's own franchise is removed, and only the best movie per franchise is kept.
Franchise = TMDB collection id, else collection name, else a title-stem heuristic.
