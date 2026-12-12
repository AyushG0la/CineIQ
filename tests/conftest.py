import os
import sys
from pathlib import Path

os.environ["CINEIQ_IGNORE_SECRETS"] = "1"  # tests must not read the developer's real secrets.toml

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cineiq import config  # noqa: E402
from cineiq.database.models import Movie  # noqa: E402
from cineiq.database.repository import MovieRepository  # noqa: E402
from cineiq.recommender import HashingEmbedder  # noqa: E402
from cineiq.seed import load_seed, load_seed_series  # noqa: E402
from cineiq.services import MovieService  # noqa: E402


def make_movie(title="Test Movie", year=2000, **kw) -> Movie:
    defaults = dict(
        overview="A sufficiently long overview describing the plot of this test movie in detail.",
        genres=["Drama"],
        keywords=["test"],
        cast=["Actor One", "Actor Two"],
        director="Jane Director",
    )
    defaults.update(kw)
    return Movie(title=title, year=year, **defaults)


@pytest.fixture
def repo():
    r = MovieRepository(":memory:")
    yield r
    r.close()


@pytest.fixture
def embedder():
    return HashingEmbedder()


@pytest.fixture
def seeded_repo(repo):
    load_seed(repo, config.SEED_PATH)
    load_seed_series(repo, config.SEED_SERIES_PATH)
    return repo


@pytest.fixture
def seeded_service(seeded_repo, embedder):
    svc = MovieService(seeded_repo, embedder)
    svc.ensure_embeddings()
    return svc
