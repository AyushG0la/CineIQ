"""Example requests shown as 'Try:' buttons. A different handful is picked for each visit.

Every example is covered by a test that checks it is understood and returns results on the bundled catalog,
so a button never leads to an empty page. Movies named here are chosen to really fit the request
(e.g. "but not with a sad ending" is only used with movies that do have a sad ending).
"""
from __future__ import annotations

import random

EXAMPLES: tuple[str, ...] = (
    "Titanic but not with a sad ending",
    "Casablanca but with a happy ending",
    "Joker but without violence",
    "feel good Bollywood comedy",
    "Hindi drama but not sad",
    "inspiring movies like Dangal",
    "emotional drama like Whiplash",
    "mind-bending Hollywood thriller after 2010",
    "something like Inception and Interstellar",
    "dark crime thriller like Se7en",
    "Korean thriller like Parasite",
    "scary but not too violent",
    "thriller from the 90s but no gore",
    "romantic movie for date night, no tragedy",
    "funny family movie for kids",
    "adventure animation like Spirited Away",
    "old classics with a happy ending",
    "sci-fi movies after 2015",
    "war movies but not too depressing",
    "heartwarming animated movie",
    "Hollywood action movies after 2015",
    "epic fantasy adventure",
    "binge-worthy crime series",
    "feel good comedy series",
    "web series like Mirzapur",
    "series like Breaking Bad",
    "mind-bending sci-fi series like Dark",
    "Hindi web series after 2018",
)


def pick_examples(n: int = 6, rng: random.Random | None = None) -> list[str]:
    """`n` different examples, in random order."""
    rng = rng or random
    return rng.sample(EXAMPLES, min(n, len(EXAMPLES)))
