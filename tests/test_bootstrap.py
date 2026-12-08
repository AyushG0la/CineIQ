from cineiq import bootstrap, config


def test_build_service_creates_database_from_seed_with_embeddings(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "b.db")
    monkeypatch.setattr(config, "EMBEDDER_KIND", "hash")
    service, notice = bootstrap.build_service(lambda name: None)
    assert notice is None and not service.tmdb_enabled
    stats = service.repo.stats()
    assert stats["total"] >= 100 and stats["with_embedding"] == stats["total"]
    assert "hi" in service.repo.language_counts()  # starter movies have their language filled in


def test_build_service_enables_tmdb_only_when_a_key_is_present(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "b.db")
    monkeypatch.setattr(config, "EMBEDDER_KIND", "hash")
    service, _ = bootstrap.build_service(lambda name: "k" * 32 if name == "TMDB_API_KEY" else None)
    assert service.tmdb_enabled


def test_build_service_is_repeatable_on_an_existing_database(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "b.db")
    monkeypatch.setattr(config, "EMBEDDER_KIND", "hash")
    first, _ = bootstrap.build_service(lambda n: None)
    n = first.repo.count()
    second, _ = bootstrap.build_service(lambda n: None)
    assert second.repo.count() == n  # no duplicate seed rows


def test_secret_falls_back_to_environment(monkeypatch):
    monkeypatch.setenv("SOME_TEST_SECRET", "value-123")
    assert bootstrap.secret("SOME_TEST_SECRET") == "value-123"
    assert bootstrap.secret("DEFINITELY_NOT_SET_ANYWHERE") is None
