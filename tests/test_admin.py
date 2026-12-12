from pathlib import Path

import pytest

from cineiq.security import LoginGuard

streamlit_testing = pytest.importorskip("streamlit.testing.v1")
ADMIN = str(Path(__file__).resolve().parent.parent / "admin_app.py")
PASSWORD = "correct-horse-battery"


# ----------------------------------------------------------------- LoginGuard
def test_guard_accepts_right_password_and_rejects_wrong_one():
    g = LoginGuard()
    assert g.check(PASSWORD, PASSWORD) is True
    assert g.check("wrong", PASSWORD) is False
    assert g.check("", PASSWORD) is False


def test_guard_refuses_when_no_password_is_configured():
    assert LoginGuard().check("", "") is False
    assert LoginGuard().check("anything", "") is False


def test_guard_handles_unicode_passwords():
    g = LoginGuard()
    assert g.check("pässwörd-密码-123", "pässwörd-密码-123") is True
    assert g.check("pässwörd-密码-124", "pässwörd-密码-123") is False


def test_guard_locks_after_five_failures_even_for_the_correct_password():
    t = [1000.0]
    g = LoginGuard(max_failures=5, lockout_seconds=900, clock=lambda: t[0])
    for _ in range(5):
        assert g.check("nope", PASSWORD) is False
    assert g.locked_for() > 0
    assert g.check(PASSWORD, PASSWORD) is False  # locked: even the right one is refused
    t[0] += 901
    assert g.locked_for() == 0
    assert g.check(PASSWORD, PASSWORD) is True


def test_guard_counts_down_attempts_and_resets_after_success():
    g = LoginGuard(max_failures=3)
    assert g.attempts_left == 3
    g.check("x", PASSWORD)
    assert g.attempts_left == 2
    assert g.check(PASSWORD, PASSWORD)
    assert g.attempts_left == 3


# ------------------------------------------------------------------ admin app
@pytest.fixture
def admin(tmp_path, monkeypatch):
    from cineiq import config

    monkeypatch.setattr(config, "DB_PATH", tmp_path / "admin.db")
    monkeypatch.setattr(config, "EMBEDDER_KIND", "hash")
    monkeypatch.delenv("TMDB_API_KEY", raising=False)
    monkeypatch.setenv("ADMIN_PASSWORD", PASSWORD)
    import streamlit as st

    st.cache_resource.clear()
    return streamlit_testing.AppTest.from_file(ADMIN, default_timeout=60)


def sign_in(app, password):
    app.text_input[0].set_value(password)
    app.button[0].click().run()
    return app


def test_admin_is_locked_when_no_password_is_configured(admin, monkeypatch):
    monkeypatch.delenv("ADMIN_PASSWORD")
    admin.run()
    assert not admin.exception
    assert any("set-admin-password" in i.value for i in admin.info)
    assert not admin.metric  # no dashboard data leaks


def test_admin_shows_login_form_and_hides_data_until_signed_in(admin):
    admin.run()
    assert not admin.exception and not admin.metric and not admin.tabs
    assert admin.text_input[0].label == "Admin password"


def test_admin_wrong_password_is_rejected_with_attempts_counter(admin):
    admin.run()
    sign_in(admin, "wrong-password-123")
    assert not admin.metric
    assert any("Wrong password" in e.value and "4 attempt" in e.value for e in admin.error)


def test_admin_locks_out_after_repeated_wrong_passwords(admin):
    admin.run()
    for _ in range(5):
        sign_in(admin, "wrong-password-123")
    assert any("Locked" in e.value or "Too many" in e.value for e in admin.error)
    sign_in(admin, PASSWORD)  # the right password is refused while locked
    assert not admin.metric


def test_admin_correct_password_shows_dashboard(admin):
    admin.run()
    sign_in(admin, PASSWORD)
    assert not admin.exception
    labels = [m.label for m in admin.metric]
    assert labels == ["Titles", "Need review", "Missing poster", "Embedded", "From TMDB", "Series"]
    assert [t.label for t in admin.tabs] == ["Review queue", "Duplicates", "Add from TMDB", "Tools"]


def test_admin_warns_owner_about_missing_language_data_and_model_fallback(admin):
    admin.run()
    sign_in(admin, PASSWORD)
    from cineiq.services.movie_service import MovieService  # noqa: F401

    # inject an old-style TMDB row (no language / votes) the way a pre-upgrade database has it
    import streamlit as st
    from cineiq import config
    import sqlite3

    con = sqlite3.connect(config.DB_PATH)
    con.execute("INSERT INTO movies (title, year, tmdb_id, source) VALUES ('Old Import', 2000, 4242, 'tmdb')")
    con.commit(); con.close()
    st.cache_resource.clear()
    admin.run()
    assert any("refresh.ps1" in w.value for w in admin.warning)


def test_admin_sign_out_returns_to_login(admin):
    admin.run()
    sign_in(admin, PASSWORD)
    [b for b in admin.button if b.label == "Sign out"][0].click().run()
    assert not admin.metric and admin.text_input[0].label == "Admin password"
