"""CineIQ: Streamlit front-end. All logic lives in the cineiq package; this file is only UI."""
from __future__ import annotations

import html

import streamlit as st

from cineiq.assistant import (
    LANGUAGE_NAMES, MOODS, AssistantSearch, ClaudeAssistant, UsageLimiter,
)
from cineiq.assistant.examples import pick_examples
from cineiq.assistant.vocab import GENRES
from cineiq.bootstrap import build_service, secret
from cineiq.recommender import COMPONENTS, Weights
from cineiq.services import MovieService, TMDBError

st.set_page_config(page_title="CineIQ", page_icon="🎬", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1250px;}
      .poster {aspect-ratio: 2/3; border-radius: 10px; display:flex; align-items:center;
               justify-content:center; text-align:center; padding:12px; font-weight:600;
               background: linear-gradient(160deg,#2b2f3a,#14161c); color:#e8e8e8;}
      .meta {color:#9aa0aa; font-size:0.85rem; margin-top:-0.4rem;}
      .chip {display:inline-block; padding:2px 10px; margin:2px 4px 2px 0; border-radius:999px;
             background:#262a33; color:#e8e8e8; font-size:0.8rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

LABELS = {
    "embedding": "Plot & theme similarity", "genre": "Genre overlap", "director": "Same director",
    "cast": "Shared cast", "keyword": "Shared themes", "year": "Release-year closeness",
}
TYPE_CHOICES = {"all": "Movies & series", "movie": "Movies only", "series": "Series only"}
REGIONS = {
    "IN": "India", "US": "United States", "GB": "United Kingdom", "CA": "Canada", "AU": "Australia",
    "AE": "UAE", "SG": "Singapore", "DE": "Germany", "FR": "France",
}
@st.cache_resource(show_spinner="Loading CineIQ (first run builds the embeddings)…")
def get_app() -> tuple[MovieService, AssistantSearch, str | None]:
    service, notice = build_service(secret)

    claude = None
    anthropic_key = secret("ANTHROPIC_API_KEY")
    if anthropic_key:
        claude = ClaudeAssistant(anthropic_key, model=secret("ASSISTANT_MODEL") or "claude-haiku-5-5")
    limit = int(secret("AI_DAILY_LIMIT") or 200)  # shared by all visitors: caps your API bill
    return service, AssistantSearch(service, claude, UsageLimiter(limit)), notice


service, assistant, embedder_notice = get_app()


# ----------------------------------------------------------------- components
def poster(movie) -> None:
    if movie.poster_url:
        st.image(movie.poster_url, use_container_width=True)
    else:
        st.markdown(f'<div class="poster">{html.escape(movie.title)}</div>', unsafe_allow_html=True)


def describe(m) -> str:
    who = f" — {m.director}" if m.director else ""
    kind = " · Series" if m.is_series else ""
    return f"{m.title} ({m.year}){kind}{who}" if m.year else f"{m.title}{kind}{who}"


def type_filter(label: str, key: str, container=st) -> str | None:
    """Movies & series / Movies only / Series only  ->  None / "movie" / "series"."""
    choice = container.radio(label, list(TYPE_CHOICES), format_func=TYPE_CHOICES.get, horizontal=True, key=key)
    return None if choice == "all" else choice


def kind_line(m) -> str:
    """'Series · 5 seasons' (or empty for a movie), shown in the small grey line under the title."""
    if not m.is_series:
        return ""
    seasons = f" · {m.seasons} season{'s' if m.seasons != 1 else ''}" if m.seasons else ""
    return f"Series{seasons}"


def region() -> str:
    return st.session_state.get("region", "IN")


def watch_panel(movie, key: str) -> None:
    """Where to watch: streaming / free / rent / buy in the chosen country."""
    if not service.tmdb_enabled:
        st.caption("Where-to-watch needs a TMDB key (see README).")
        return
    try:
        info = service.where_to_watch(movie.id, region())
    except TMDBError as exc:
        st.caption(f"Couldn't check streaming right now: {exc}")
        return
    if info is None:
        st.caption("No streaming data found for this title.")
        return
    if not info.available:
        st.caption(f"Not listed on any service in {REGIONS.get(info.region, info.region)}.")
    for label, providers in (("Stream", info.stream), ("Free", info.free), ("Rent", info.rent), ("Buy", info.buy)):
        if providers:
            names = ", ".join(p.name for p in providers[:6])
            st.markdown(f"**{label}:** {html.escape(names)}")
    if info.link:
        st.link_button("Open watch options", info.link, key=f"wl{key}")
    st.caption("Streaming data from JustWatch via TMDB. Availability changes often.")


def movie_card(
    movie, key: str, note: str = "", reasons: list[str] | None = None, score: float | None = None
) -> None:
    poster(movie)
    st.markdown(f"**{movie.title}**")
    rating = f" · ★ {movie.vote_average:.1f}" if movie.vote_average else ""
    lang = LANGUAGE_NAMES.get(movie.language, "")
    match = f" · {int(round(score * 100))}% match" if score is not None else ""
    kind = kind_line(movie)
    st.markdown(
        f"<div class='meta'>{kind + ' · ' if kind else ''}{movie.year or ''}{rating}{match}"
        f"{' · ' + html.escape(lang) if lang else ''}</div>",
        unsafe_allow_html=True,
    )
    if note:
        st.caption(note)
    with st.expander("Details & where to watch"):
        if movie.genres:
            st.caption(" · ".join(movie.genres))
        if movie.director:
            st.write(f"**{'Created by' if movie.is_series else 'Director'}:** {movie.director}")
        if movie.is_series and movie.episodes:
            st.caption(f"{movie.episodes} episodes")
        st.write(movie.overview or "_no overview_")
        if reasons:
            st.caption("Why: " + "; ".join(reasons))
        watch_panel(movie, key)


def grid(items, per_row: int = 5):
    for start in range(0, len(items), per_row):
        cols = st.columns(per_row)
        for col, item in zip(cols, items[start : start + per_row]):
            yield col, item


def sidebar_weights() -> Weights:
    defaults = Weights()
    with st.sidebar.expander("Tune the engine", expanded=False):
        st.caption("Relative importance of each signal (auto-normalized).")
        vals = {n: st.slider(LABELS[n], 0.0, 1.0, float(getattr(defaults, n)), 0.01) for n in COMPONENTS}
    if sum(vals.values()) == 0:
        st.sidebar.warning("All weights are zero; using defaults.")
        return defaults
    return Weights(**vals)


# ------------------------------------------------------------------ ask page
def ask_page() -> None:
    st.title("🎬 Ask CineIQ")
    st.caption("Describe what you feel like watching: a movie or series you like, a mood, a genre, a language, "
               "a decade, or what you want to avoid.")

    with st.form("ask", clear_on_submit=False):
        query = st.text_input("What are you in the mood for?", key="ask_query",
                              placeholder="e.g. Titanic but not with a sad ending")
        submitted = st.form_submit_button("Find something to watch", type="primary")
    use_ai = assistant.claude is not None  # automatic: used when a key is configured, invisible otherwise

    # A new random set for every visit / page refresh; it stays put while you click around.
    if "examples" not in st.session_state:
        st.session_state["examples"] = pick_examples(6)
    head, shuffle = st.columns([5, 1])
    head.write("Try:")
    if shuffle.button("🔀 More ideas", key="shuffle_examples"):
        st.session_state["examples"] = pick_examples(6)
        st.rerun()
    cols = st.columns(3)
    for i, ex in enumerate(st.session_state["examples"]):
        if cols[i % 3].button(ex, key=f"ex{i}", use_container_width=True):
            st.session_state["pending_query"] = ex
            st.rerun()

    pending = st.session_state.pop("pending_query", None)
    if pending:
        query, submitted = pending, True
        use_ai = assistant.claude is not None
    if not submitted or not query.strip():
        return

    with st.spinner("Thinking…"):
        result = assistant.search(query, k=12, use_ai=use_ai)

    intent = result.intent
    chips = (
        [f"like {s.title}" for s in intent.seeds]
        + [f"{MOODS[m].emoji} {MOODS[m].label}" for m in intent.moods if m in MOODS]
        + [f"genre: {g}" for g in intent.genres_include]
        + [f"not {g}" for g in intent.genres_exclude]
        + [f"avoid: {a.replace('_', ' ')}" for a in intent.avoid]
        + [LANGUAGE_NAMES.get(c, c) for c in intent.languages]
        + ([{"movie": "movies only", "series": "series only"}[intent.media_type]] if intent.media_type else [])
    )
    if intent.year_min or intent.year_max:
        chips.append(f"{intent.year_min or ''}–{intent.year_max or ''}")
    if chips:
        st.markdown("I understood: " + "".join(f"<span class='chip'>{html.escape(c)}</span>" for c in chips),
                    unsafe_allow_html=True)
    st.caption("Interpreted by " + ("Claude" if result.ai_used else "the built-in rules"))
    for note in result.notes:
        st.caption(f"ℹ️ {note}")
    if result.removed_for_risk:
        st.caption(f"{result.removed_for_risk} titles were left out because their plots suggest what you want to avoid.")

    if not result.hits:
        st.warning("No matches. Try fewer conditions or different words.")
        return
    for col, hit in grid(result.hits):
        with col:
            note = hit.review.note if hit.review and hit.review.note else ""
            movie_card(hit.movie, f"a{hit.movie.id}", note, hit.reasons, score=hit.score)


# ---------------------------------------------------------------- browse page
def browse_page() -> None:
    st.title("🎞️ Browse")
    media = type_filter("Show", "browse_type")
    counts = service.repo.genre_counts(media)
    lang_counts = service.repo.language_counts(media)

    mood_keys = list(MOODS)
    mood = st.radio("Mood", ["Any"] + mood_keys, horizontal=True,
                    format_func=lambda k: "Any" if k == "Any" else f"{MOODS[k].emoji} {MOODS[k].label}")

    c1, c2, c3 = st.columns(3)
    genres = c1.multiselect("Genres", [g for g in GENRES if g in counts],
                            format_func=lambda g: f"{g} ({counts[g]})")
    langs = c2.multiselect("Language", list(lang_counts),
                           format_func=lambda c: f"{LANGUAGE_NAMES.get(c, c)} ({lang_counts[c]})")
    sort = c3.selectbox("Sort by", ["popularity", "rating", "newest", "oldest", "title"])
    y1, y2 = st.slider("Release year", 1900, 2026, (1900, 2026))

    if mood != "Any":
        genres = list(dict.fromkeys(genres + list(MOODS[mood].boost_genres[:3]))) if not genres else genres
    page_size = 20
    movies, total = service.repo.browse(
        genres=genres, languages=langs, year_min=y1 if y1 > 1900 else None,
        year_max=y2 if y2 < 2026 else None, media_type=media, sort=sort, limit=500,
    )
    if mood != "Any" and movies:  # order the filtered set by how well each movie fits the mood
        movies = _rank_by_mood(movies, mood)
    pages = max(1, -(-len(movies) // page_size))
    page = st.number_input("Page", 1, pages, 1) if pages > 1 else 1
    st.caption(f"{total} matching titles" + (" (showing the best 500)" if total > 500 else ""))
    for col, m in grid(movies[(page - 1) * page_size : page * page_size]):
        with col:
            movie_card(m, f"b{m.id}")


def _rank_by_mood(movies, mood_key: str):
    import numpy as np

    rec = service.get_recommender()
    pos = [(i, rec.row_of(m.id)) for i, m in enumerate(movies) if m.id in rec]
    if not pos:
        return movies
    q = service.embedder.encode([MOODS[mood_key].description])[0]
    sims = rec.matrix[[r for _, r in pos]] @ q
    order = [pos[j][0] for j in np.argsort(-sims)]
    seen = set(order)
    return [movies[i] for i in order] + [m for i, m in enumerate(movies) if i not in seen]


# ---------------------------------------------------------------- discover page
def discover_page() -> None:
    st.title("🎬 CineIQ")
    st.caption("Pick a movie or series you like and get similar ones, ranked by plot meaning and metadata.")

    weights = sidebar_weights()
    k = st.sidebar.slider("Number of recommendations", 5, 20, 10)
    one_per_franchise = st.sidebar.toggle("One title per franchise", value=True)
    rec_type = type_filter("Recommend", "rec_type", st.sidebar)

    st.text_input("Search a movie or series", key="query",
                  placeholder="e.g. Inception, Dangal, Breaking Bad, Mirzapur")
    query = st.session_state.get("query", "").strip()
    if not query:
        st.write("Not sure where to start? Try one of these:")
        picks = ["Inception", "Parasite", "Breaking Bad", "Dangal", "Mirzapur", "Toy Story"]
        cols = st.columns(len(picks))
        for col, p in zip(cols, picks):
            col.button(p, use_container_width=True, on_click=lambda p=p: st.session_state.update(query=p))
        return

    matches = service.search(query, limit=10)
    if not matches:
        st.warning(f"“{query}” isn't in the catalog yet. Try another spelling, or use Ask CineIQ.")
        return

    by_id = {m.id: m for m in matches}
    seed_id = st.selectbox("Did you mean…" if len(matches) > 1 else "Match", list(by_id),
                           format_func=lambda i: describe(by_id[i]))
    seed = by_id[seed_id]

    left, right = st.columns([1, 4])
    with left:
        poster(seed)
    with right:
        st.subheader(seed.label)
        st.markdown(f"<div class='meta'>{html.escape(' · '.join(seed.genres))}</div>", unsafe_allow_html=True)
        if kind_line(seed):
            st.markdown(f"<div class='meta'>{html.escape(kind_line(seed))}"
                        f"{f' · {seed.episodes} episodes' if seed.episodes else ''}</div>", unsafe_allow_html=True)
        if seed.director:
            st.write(f"**{'Created by' if seed.is_series else 'Director'}:** {seed.director}")
        if seed.cast:
            st.write(f"**Cast:** {', '.join(seed.cast)}")
        st.write(seed.overview)
        with st.expander("Where to watch"):
            watch_panel(seed, f"seed{seed.id}")

    st.divider()
    st.subheader("Because you liked this")
    try:
        recs = service.recommend(
            seed.id, k=k, weights=weights, one_per_franchise=one_per_franchise, media_type=rec_type
        )
    except KeyError:
        st.error("Recommendations for this movie aren't ready yet. Please try another title.")
        return

    for col, rec in grid(recs):
        with col:
            poster(rec.movie)
            st.markdown(f"**{rec.movie.title}**")
            kind = kind_line(rec.movie)
            st.markdown(
                f"<div class='meta'>{kind + ' · ' if kind else ''}{rec.movie.year or ''} · "
                f"{int(round(rec.score * 100))}% match</div>",
                unsafe_allow_html=True,
            )
            with st.expander("Why this?"):
                for name in COMPONENTS:
                    st.caption(f"{LABELS[name]}: {rec.breakdown[name]:.0%}")
                    st.progress(min(max(rec.breakdown[name], 0.0), 1.0))
                st.caption(f"Raw embedding cosine: {rec.cosine:.3f}")
            with st.expander("Where to watch"):
                watch_panel(rec.movie, f"r{rec.movie.id}")


PAGES = {"Ask CineIQ": ask_page, "Discover": discover_page, "Browse": browse_page}
page = st.sidebar.radio("Page", list(PAGES), label_visibility="collapsed")
st.sidebar.selectbox("Watch in", list(REGIONS), key="region", format_func=lambda c: REGIONS[c])
if embedder_notice:  # details go to the owner (admin app); visitors just get an honest one-liner
    st.sidebar.warning("Basic mode: suggestions are keyword-based right now.")
PAGES[page]()
st.divider()
st.caption(
    "This product uses the TMDB API but is not endorsed or certified by TMDB. "
    "Streaming availability data provided by JustWatch."
)
