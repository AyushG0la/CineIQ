# CineIQ: interview notes (matched to this codebase)

## 30-second pitch
CineIQ is a content-based movie recommender. Each movie's plot, genres, themes, director and cast become one text,
which Sentence-Transformers (all-MiniLM-L6-v2, 384-d) turns into an embedding. Recommendations blend embedding cosine
similarity with weighted metadata signals, then franchise de-duplication keeps the list diverse. Data lives in SQLite
with FTS5 search, comes from TMDB through a retrying client, and is deployed on Streamlit Cloud.

## Decisions and the reasons behind them
| Decision | Why |
|---|---|
| TF-IDF -> embeddings | TF-IDF matches exact words only; embeddings capture meaning ("thief in dreams" ~ "burglar in minds") |
| Hybrid scoring | Embeddings miss explicit facts (same director); metadata misses themes. Each covers the other's gap |
| Per-query min-max of cosine | Raw cosines sit in a narrow band (e.g. 0.2-0.6), so without rescaling the 0.55 weight would be diluted next to 0-1 metadata signals. Trade-off: the top item always gets embedding=1.0 |
| Overlap coefficient for cast | Cast lists are short; Jaccard would be tiny even for 2 of 3 shared actors |
| SQLite over JSON | Indexes, constraints, transactions, FTS5. Would move to PostgreSQL (+ pgvector) for concurrent writers or millions of rows |
| FTS5 over LIKE | Inverted index, BM25 ranking, prefix queries. Queries are tokenized and quoted so user input can't inject FTS operators |
| Embeddings stored in DB, keyed by model name | Computed once; switching model re-embeds automatically; editing a movie's text invalidates only its vector |
| Recommender abstract base class | UI/service depend on `Recommender`, so engines are swappable (Dependency Inversion) |
| Franchise de-dup | Sequels are near-identical text, so they would crowd out variety |

## The assistant feature (Ask CineIQ)
- **Pipeline:** sentence -> `SearchIntent` (reference movies, moods, genres in/out, avoid-list, languages, years, free text)
  -> filter -> rank -> optional Claude double-check. The intent object is the contract between parser and search, so the
  rule parser and Claude are interchangeable (same Dependency-Inversion idea as the `Recommender` interface).
- **Two parsers on purpose:** a deterministic rule parser (free, offline, testable) and Claude. If Claude errors, is
  disabled or the daily budget is spent, the rules take over, so the feature degrades instead of breaking.
- **Negation handling:** "not with a sad ending" must not turn into "wants sad". A negator within 3 words flips a mood into
  an avoid-filter; matched phrases are blanked out so "south indian" doesn't also trigger "indian".
- **Ranking:** similarity to reference movie(s) and to the mood description (both min-max scaled), a small quality prior, genre
  boosts, minus a risk penalty for the avoid-list; very risky movies are dropped. Franchise de-dup still applies.
- **Be upfront about the limit:** the data has no endings. The avoid-filter is a plot-word + genre + embedding estimate, and
  Claude's check is a second opinion that may answer "unsure". Say this before an interviewer finds it.
- **LLM safety:** Claude's JSON is validated against our own vocabulary (unknown moods/genres dropped, strings length-capped,
  notes stripped of markup), request text is passed as data not instructions, and a rolling usage cap protects the bill.
- **Where to watch:** TMDB `/watch/providers` (JustWatch data, attribution shown), per-country, cached 12 h; starter movies get
  their TMDB id resolved by title+year the first time and it's remembered.
- **Migrations:** `init_schema` adds new columns to old databases with ALTER TABLE, so existing data survives upgrades.

## Likely questions, with honest answers drawn from this code
- **How are weights chosen?** Set by judgement, then sanity-checked with `scripts/evaluate.py` (ablation: embedding-only vs metadata-only vs hybrid). Say plainly that the labelled set is small and hand-made. Next step: tune on larger labelled data or user clicks.
- **Cold start?** Content-based, so a new movie is recommendable as soon as it has text and an embedding. There is no user model, so no new-user problem either.
- **Scaling?** Brute-force matrix product is fine for thousands of movies. For millions: FAISS / pgvector approximate nearest neighbours, retrieve top-N candidates first, then apply metadata scoring only to those.
- **Multi-match disambiguation?** `MovieService.search_tmdb` puts exact title matches first, then sorts by popularity; the UI shows "Did you mean…" with year and director.
- **API failures?** `TMDBClient._get`: retries on network errors, 5xx and 429 (honours Retry-After), exponential backoff, fails fast on 401/404.
- **How do you test a recommender?** Deterministic hashing embedder for unit tests, synthetic vectors with known geometry for ranking tests (e.g. embedding-only weights must order by cosine), mocked TMDB for the client, Streamlit's AppTest for the UI.
- **SOLID example?** Repository only does SQL; `Recommender` is an interface; `MovieService` receives its repository, embedder and TMDB client by constructor (dependency injection).
- **Weaknesses?** Small catalog; no personalization or collaborative signal; franchise title heuristic can false-positive (e.g. different movies sharing a stem); hybrid weights not learned; evaluation set is tiny.
- **What next?** Learn weights from feedback, add a taste profile from several liked movies, ANN index, A/B testing, collaborative filtering for a true hybrid.

## Keep your resume honest
The original resume line says "380+ automated tests". This rebuild has **242**. Either extend the suite until the number is true,
or change the resume to the real count. Interviewers do ask to see the tests.
