"""Franchise detection and de-duplication, so five sequels don't fill the whole list."""
from __future__ import annotations

import re
from typing import Callable, Sequence, TypeVar

from ..database.models import Movie

T = TypeVar("T")

_ROMAN = r"(?:ii|iii|iv|v|vi|vii|viii|ix|x)"


def _clean(s: str) -> str:
    return re.sub(r"[^\w]+", " ", s.lower(), flags=re.UNICODE).strip()


def title_stem(title: str) -> str:
    """Fallback franchise guess from the title alone.

    'Terminator 2: Judgment Day' -> 'terminator'   'Dune: Part Two' -> 'dune'
    'John Wick: Chapter 2' -> 'john wick'          'Iron Man' -> 'iron man'
    """
    stem = _clean(title.split(":")[0])
    stem = re.sub(r"\b(?:part|chapter|vol|volume)\s+\w+$", "", stem).strip()
    stem = re.sub(rf"\b(?:\d{{1,2}}|{_ROMAN})$", "", stem).strip()
    return stem or _clean(title)


def franchise_key(m: Movie) -> str:
    """Best available franchise identity: TMDB collection id > collection name > title stem."""
    if m.collection_id is not None:
        return f"tmdb:{m.collection_id}"
    if m.collection_name:
        return f"name:{_clean(m.collection_name)}"
    return f"title:{title_stem(m.title)}"


def apply_franchise_rules(
    ranked: Sequence[T],
    seed: Movie,
    get_movie: Callable[[T], Movie],
    one_per_franchise: bool = True,
    exclude_seed_franchise: bool = True,
) -> list[T]:
    """Keep ranking order; optionally drop the seed's own franchise and repeats of any franchise."""
    seed_key = franchise_key(seed)
    seen: set[str] = set()
    out: list[T] = []
    for item in ranked:
        key = franchise_key(get_movie(item))
        if exclude_seed_franchise and key == seed_key:
            continue
        if one_per_franchise:
            if key in seen:
                continue
            seen.add(key)
        out.append(item)
    return out
