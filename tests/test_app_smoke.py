"""Runs the real Streamlit script headlessly (offline hashing embedder, temp database)."""
from pathlib import Path

import pytest

streamlit_testing = pytest.importorskip("streamlit.testing.v1")
APP = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture
def app(tmp_path, monkeypatch):
    from cineiq import config

    # config is read at import time, so patch the attributes (env vars would arrive too late)
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "t.db")
    monkeypatch.setattr(config, "EMBEDDER_KIND", "hash")
    for name in ("ADMIN_PASSWORD", "TMDB_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    import streamlit as st

    st.cache_resource.clear()
    return streamlit_testing.AppTest.from_file(APP, default_timeout=60)


def go(app, page):
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception


def test_landing_page_is_ask_cineiq(app):
    app.run()
    assert not app.exception
    assert "Ask CineIQ" in app.title[0].value


def test_ask_page_answers_a_natural_language_request(app):
    app.run()
    app.text_input(key="ask_query").set_value("Dangal but not with a sad ending")
    [b for b in app.button if b.label == "Find something to watch"][0].click().run()
    assert not app.exception
    understood = [m.value for m in app.markdown if "I understood" in m.value]
    assert understood and "like Dangal" in understood[0] and "avoid: sad ending" in understood[0]
    assert len([e for e in app.expander if e.label == "Details & where to watch"]) >= 3
    assert any("% match" in m.value for m in app.markdown)  # same score display as the Discover page


def test_site_does_not_advertise_api_keys_movie_totals_or_model_names(app):
    app.run()
    shown = " ".join(
        [i.value for i in app.info] + [c.value for c in app.caption] + [w.value for w in app.warning]
        + [m.value for m in app.markdown]
    )
    assert "ANTHROPIC" not in shown and "API key" not in shown
    assert "model:" not in shown and "movies ·" not in shown
    assert not app.toggle  # no confusing disabled "Use AI" switch


def _example_labels(app):
    from cineiq.assistant import EXAMPLES

    return [b.label for b in app.button if b.label in EXAMPLES]


def test_six_try_buttons_from_the_pool_and_never_the_dangal_sad_ending_one(app):
    import random

    random.seed(1)
    app.run()
    labels = _example_labels(app)
    assert len(labels) == 6 and len(set(labels)) == 6
    from cineiq.assistant import EXAMPLES

    assert not any(e.startswith("Dangal but not") for e in EXAMPLES)


def test_try_buttons_differ_between_visits(app):
    import random

    seen = set()
    for seed in (1, 2, 3, 4):
        random.seed(seed)
        fresh = streamlit_testing.AppTest.from_file(APP, default_timeout=60).run()  # a new visitor/session
        seen.add(tuple(_example_labels(fresh)))
    assert len(seen) >= 3


def test_try_buttons_stay_stable_while_clicking_around_but_shuffle_on_request(app):
    import random

    random.seed(5)
    app.run()
    before = _example_labels(app)
    app.sidebar.radio[0].set_value("Browse").run()
    app.sidebar.radio[0].set_value("Ask CineIQ").run()
    assert _example_labels(app) == before  # same visit = same buttons
    random.seed(99)
    [b for b in app.button if b.key == "shuffle_examples"][0].click().run()
    assert _example_labels(app) != before


def test_clicking_a_try_button_runs_that_search(app):
    app.run()
    label = _example_labels(app)[0]
    [b for b in app.button if b.label == label][0].click().run()
    assert not app.exception
    assert any("I understood" in m.value for m in app.markdown)


def test_browse_page_lists_movies_with_filters(app):
    app.run()
    go(app, "Browse")
    app.multiselect[0].set_value(["Comedy"]).run()
    assert not app.exception
    assert any("matching titles" in c.value for c in app.caption)


def test_discover_search_shows_recommendations(app):
    app.run()
    go(app, "Discover")
    app.text_input(key="query").set_value("inception").run()
    assert not app.exception
    assert any("Because you liked this" in s.value for s in app.subheader)
    assert len(app.expander) >= 10


def test_discover_unknown_movie_shows_warning(app):
    app.run()
    go(app, "Discover")
    app.text_input(key="query").set_value("zzzzqqqq").run()
    assert not app.exception and len(app.warning) == 1


def test_where_to_watch_explains_missing_tmdb_key(app):
    app.run()
    go(app, "Discover")
    app.text_input(key="query").set_value("inception").run()
    assert any("TMDB key" in c.value for c in app.caption)


def test_public_site_has_no_admin_page_or_owner_only_messages(app, monkeypatch):
    monkeypatch.setenv("ADMIN_PASSWORD", "correct-horse-battery")  # even with a password configured
    app.run()
    assert "Admin" not in app.sidebar.radio[0].options
    shown = " ".join(w.value for w in app.sidebar.warning) + " ".join(c.value for c in app.caption)
    assert "refresh.ps1" not in shown and "ADMIN_PASSWORD" not in shown


def test_public_site_shows_tmdb_and_justwatch_credit(app):
    app.run()
    text = " ".join(c.value for c in app.caption)
    assert "TMDB" in text and "not endorsed or certified by TMDB" in text and "JustWatch" in text


def test_public_site_has_three_pages_and_no_how_it_works(app):
    app.run()
    assert list(app.sidebar.radio[0].options) == ["Ask CineIQ", "Discover", "Browse"]
