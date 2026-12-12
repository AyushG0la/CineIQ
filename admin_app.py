"""CineIQ admin dashboard. A SEPARATE app: run it on your own computer with .\\admin.ps1.

It is deliberately not part of the public site (app.py), so visitors can never reach it.
It edits the same local database; to publish your changes, commit data/cineiq.db (see README).
"""
from __future__ import annotations

import streamlit as st

from cineiq.bootstrap import build_service, secret
from cineiq.security import LoginGuard
from cineiq.services import MovieService, TMDBError

st.set_page_config(page_title="CineIQ Admin", page_icon="🛠️", layout="wide")


@st.cache_resource(show_spinner="Opening the CineIQ database…")
def get_service() -> tuple[MovieService, str | None]:
    return build_service(secret)


@st.cache_resource
def get_guard() -> LoginGuard:
    return LoginGuard()  # one guard per server process, so refreshing the page doesn't reset the lockout


def login() -> bool:
    password = secret("ADMIN_PASSWORD")
    if not password:
        st.info(
            "No admin password is set, so the dashboard is locked. Run `.\\set-admin-password.ps1` "
            "(it creates one and saves it), then restart this app."
        )
        return False
    if st.session_state.get("admin_ok") is True:
        return True

    guard = get_guard()
    with st.form("login"):
        entered = st.text_input("Admin password", type="password")
        submitted = st.form_submit_button("Sign in", type="primary")
    if submitted:
        wait = guard.locked_for()
        if wait:
            st.error(f"Too many wrong attempts. Try again in {wait // 60 + 1} minute(s).")
        elif guard.check(entered, password):
            st.session_state["admin_ok"] = True
            st.rerun()
        elif guard.locked_for():
            st.error("Too many wrong attempts. Locked for 15 minutes.")
        else:
            st.error(f"Wrong password. {guard.attempts_left} attempt(s) left before a 15-minute lock.")
    return False


def dashboard() -> None:
    service, notice = get_service()
    repo = service.repo
    st.title("🛠️ CineIQ Admin")
    top = st.columns([6, 1])
    top[0].caption("Local only. Changes here live in your database file; commit it to publish them.")
    if top[1].button("Sign out"):
        st.session_state["admin_ok"] = False
        st.rerun()

    if notice:
        st.warning(notice)
    stale = len(repo.tmdb_ids_missing_details())
    if stale:
        st.warning(
            f"{stale} imported titles are missing language / vote data, so language filters skip them. "
            "Run `.\\refresh.ps1` once."
        )

    s = repo.stats()
    c = st.columns(6)
    c[0].metric("Titles", s["total"])
    c[5].metric("Series", s["series"])
    c[1].metric("Need review", s["needs_review"])
    c[2].metric("Missing poster", s["missing_poster"])
    c[3].metric("Embedded", f"{s['with_embedding']}/{s['total']}")
    c[4].metric("From TMDB", s["from_tmdb"])

    tab_review, tab_dupes, tab_tmdb, tab_tools = st.tabs(["Review queue", "Duplicates", "Add from TMDB", "Tools"])

    with tab_review:
        queue = repo.review_queue()
        if not queue:
            st.success("Nothing to review.")
        for m in queue[:100]:
            with st.expander(f"{m.label}: {m.review_reason}"):
                st.write(m.overview or "_no overview_")
                a, b = st.columns(2)
                if a.button("Mark resolved", key=f"ok{m.id}"):
                    repo.clear_flag(m.id)
                    st.rerun()
                if b.button("Delete title", key=f"del{m.id}"):
                    repo.delete(m.id)
                    service.invalidate()
                    st.rerun()
        if len(queue) > 100:
            st.caption(f"Showing 100 of {len(queue)}.")

    with tab_dupes:
        groups = repo.find_duplicates()
        if not groups:
            st.success("No likely duplicates.")
        for g in groups[:100]:
            st.write(" • ".join(f"{m.label} [id {m.id}, {m.source}]" for m in g))

    with tab_tmdb:
        if not service.tmdb_enabled:
            st.info("Add `TMDB_API_KEY` to `.streamlit/secrets.toml` to search TMDB and import movies and series.")
        else:
            kind = st.radio("Look for", ["all", "movie", "series"], horizontal=True, key="tmdb_kind",
                            format_func={"all": "Movies & series", "movie": "Movies", "series": "Series"}.get)
            q = st.text_input("Search TMDB", key="tmdb_q")
            if q:
                try:
                    for cand in service.search_tmdb(q, kind)[:8]:
                        a, b = st.columns([5, 1])
                        a.write(f"**{cand.label}** (popularity {cand.popularity:.0f})")
                        a.caption((cand.overview[:160] + "…") if cand.overview else "no overview")
                        if cand.already_local:
                            b.caption("in catalog")
                        elif b.button("Add", key=f"add{cand.tmdb_id}"):
                            service.add_from_tmdb(cand.tmdb_id)
                            st.rerun()
                except TMDBError as exc:
                    st.error(str(exc))

    with tab_tools:
        if st.button("Rebuild embeddings for titles that need them"):
            n = service.ensure_embeddings()
            st.success(f"Embedded {n} title(s).")
        st.caption(f"Embedding model in use: `{service.embedder.name}`")


if st.session_state.get("admin_ok") is not True:
    st.title("🛠️ CineIQ Admin")
if login():
    dashboard()
