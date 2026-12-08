import pytest

from cineiq import config
from cineiq.seed import parse_seed_line, read_seed
from cineiq.services import validate_movie


def test_seed_file_parses_and_is_big_enough():
    assert len(read_seed(config.SEED_PATH)) >= 100


def test_seed_titles_are_unique_per_year():
    keys = [(m.title.lower(), m.year) for m in read_seed(config.SEED_PATH)]
    assert len(keys) == len(set(keys))


def test_every_seed_movie_passes_validation():
    bad = {m.title: validate_movie(m) for m in read_seed(config.SEED_PATH) if validate_movie(m)}
    assert bad == {}


def test_collections_have_at_least_two_members():
    from collections import Counter

    counts = Counter(m.collection_name for m in read_seed(config.SEED_PATH) if m.collection_name)
    assert all(c >= 2 for c in counts.values())


def test_parse_line_fields():
    m = parse_seed_line("Heat|1995|Michael Mann|Al Pacino;Robert De Niro|Crime;Drama|heist;cop||A detective hunts a crew of thieves.")
    assert (m.title, m.year, m.cast, m.genres, m.collection_name) == ("Heat", 1995, ["Al Pacino", "Robert De Niro"], ["Crime", "Drama"], None)


def test_parse_line_rejects_wrong_field_count():
    with pytest.raises(ValueError):
        parse_seed_line("only|three|fields")


def test_eval_titles_exist_in_seed():
    import json

    titles = {m.title.lower() for m in read_seed(config.SEED_PATH)}
    pairs = json.loads(config.EVAL_PATH.read_text(encoding="utf-8"))
    missing = [t for seed, rel in pairs.items() for t in [seed, *rel] if t.lower() not in titles]
    assert missing == []
