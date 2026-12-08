import json

import pytest
import requests

from cineiq.assistant import (
    AssistantError, AssistantSearch, ClaudeAssistant, RuleBasedParser, UsageLimiter,
)
from cineiq.assistant.intent import negated
from cineiq.assistant.llm import parse_reply
from conftest import make_movie

CATALOG = {"shiddat": "Shiddat", "dangal": "Dangal", "inception": "Inception", "interstellar": "Interstellar"}


def parser():
    return RuleBasedParser(lambda phrase: make_movie(CATALOG[phrase]) if phrase in CATALOG else None)


# ------------------------------------------------------------------ rule parser
def test_the_original_request_movie_x_but_not_with_sad_ending():
    i = parser().parse("movie shiddat but not with sad ending")
    assert i.title_phrases == ["shiddat"]
    assert i.avoid == ["sad_ending"]
    assert i.moods == []  # "sad" is negated, so it must NOT become a wanted mood


@pytest.mark.parametrize(
    "text", ["dangal but without sad ending", "dangal but no tragic ending", "dangal with a happy ending",
             "dangal, nothing depressing", "dangal but not heartbreaking"],
)
def test_many_ways_of_saying_no_sad_ending(text):
    assert "sad_ending" in parser().parse(text).avoid


def test_sad_without_negation_is_a_mood_not_an_avoid():
    i = parser().parse("i want a sad movie that makes me cry")
    assert "sad" in i.moods and i.avoid == []


def test_like_phrase_with_two_titles():
    i = parser().parse("something like inception and interstellar")
    assert i.title_phrases == ["inception", "interstellar"]


def test_genre_language_and_mood_extraction():
    i = parser().parse("feel good bollywood comedy")
    assert i.moods == ["feel_good"] and i.genres_include == ["Comedy"] and i.languages == ["hi"]


def test_negated_genre_is_excluded_not_included():
    i = parser().parse("thriller but not horror")
    assert i.genres_include == ["Thriller"] and i.genres_exclude == ["Horror"]


def test_hollywood_and_south_indian_language_mapping():
    assert parser().parse("hollywood action").languages == ["en"]
    assert set(parser().parse("south indian action movies").languages) == {"ta", "te", "ml", "kn"}


@pytest.mark.parametrize(
    "text,lo,hi",
    [("comedies from the 90s", 1990, 1999), ("action movies of the 2010s", 2010, 2019),
     ("thriller after 2015", 2015, None), ("war movies before 1970", None, 1970),
     ("old classics", None, 1989)],
)
def test_year_phrases(text, lo, hi):
    i = parser().parse(text)
    assert (i.year_min, i.year_max) == (lo, hi)


def test_recent_uses_given_year():
    assert parser().parse("latest thriller", today_year=2026).year_min == 2022


def test_unknown_text_becomes_free_text_search():
    i = parser().parse("a man trapped on a deserted island with a volleyball")
    assert i.free_text and i.understood_anything


def test_empty_query_is_not_understood():
    assert not parser().parse("   ").understood_anything


def test_negation_window_is_three_words():
    text = "not with a sad"
    assert negated(text, text.index("sad"))  # "not" is exactly 3 words back
    text = "not at all really sad"
    assert not negated(text, text.index("sad"))  # "not" is 4 words back: too far
    assert not negated("i love movies and then sad", 23)


# --------------------------------------------------------------------- limiter
def test_limiter_blocks_then_recovers_after_window():
    t = [0.0]
    lim = UsageLimiter(2, window_seconds=10, clock=lambda: t[0])
    lim.record(); lim.record()
    assert not lim.can() and lim.remaining == 0
    t[0] = 11.0
    assert lim.can() and lim.remaining == 2


# ------------------------------------------------------------------ llm parsing
def test_parse_reply_keeps_only_allowed_values():
    i = parse_reply({
        "title_phrases": ["Shiddat", 5, "x" * 500],
        "moods": ["feel_good", "made_up"], "genres_include": ["comedy", "Nonsense"],
        "avoid": ["sad_ending", "<script>"], "languages": ["hi", "english", "EN!"],
        "year_min": 1999, "year_max": "2000", "free_text": "  space heist  ",
    })
    assert i.moods == ["feel_good"] and i.genres_include == ["Comedy"] and i.avoid == ["sad_ending"]
    assert i.languages == ["hi"] and i.year_min == 1999 and i.year_max is None
    assert i.source == "claude" and i.title_phrases[0] == "Shiddat" and len(i.title_phrases[1]) == 100


def test_parse_reply_survives_wrong_types():
    i = parse_reply({"moods": "feel_good", "avoid": None, "year_min": True, "free_text": 7})
    assert i.moods == [] and i.avoid == [] and i.year_min is None and i.free_text == ""


class FakeResp:
    def __init__(self, status=200, text=""):
        self.status_code, self._text = status, text

    def json(self):
        return {"content": [{"type": "text", "text": self._text}]}


class FakeSession:
    def __init__(self, *responses):
        self.responses, self.calls = list(responses), []

    def post(self, url, headers=None, json=None, timeout=None):
        self.calls.append((url, headers, json))
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def claude(*responses):
    return ClaudeAssistant("sk-test", session=FakeSession(*responses))


def test_claude_request_shape_and_json_inside_prose():
    c = claude(FakeResp(text='Sure! {"title_phrases": ["Shiddat"], "avoid": ["sad_ending"]} hope it helps'))
    intent = c.parse("Shiddat but not sad")
    assert intent.title_phrases == ["Shiddat"] and intent.avoid == ["sad_ending"] and intent.query
    url, headers, body = c._session.calls[0]
    assert url == "https://api.anthropic.com/v1/messages"
    assert headers["x-api-key"] == "sk-test" and headers["anthropic-version"] == "2023-06-01"
    assert body["model"] and body["max_tokens"] and body["system"] and body["messages"][0]["role"] == "user"


@pytest.mark.parametrize("bad", [FakeResp(500), FakeResp(text="no json here"), FakeResp(text="{broken"),
                                 FakeResp(text=""), requests.ConnectionError("down")])
def test_claude_failures_raise_assistant_error(bad):
    with pytest.raises(AssistantError):
        claude(bad).parse("anything")


def test_claude_requires_key():
    with pytest.raises(AssistantError):
        ClaudeAssistant("")


def test_review_ignores_unknown_ids_and_bad_verdicts():
    movies = [make_movie("A"), make_movie("B")]
    movies[0].id, movies[1].id = 1, 2
    reply = {"results": [{"id": 1, "verdict": "bad", "note": "dies <b>at</b> end"}, {"id": 99, "verdict": "good"},
                         {"id": 2, "verdict": "maybe"}, "junk"]}
    out = claude(FakeResp(text=json.dumps(reply))).review("q", movies)
    assert list(out) == [1] and out[1].verdict == "bad" and "<" not in out[1].note


# ----------------------------------------------------------------------- search
def make_search(seeded_service, claude_client=None, limiter=None):
    return AssistantSearch(seeded_service, claude_client, limiter)


def test_find_title_exact_and_not_fooled_by_partial(seeded_service):
    a = make_search(seeded_service)
    assert a.find_title("dangal").title == "Dangal"
    assert a.find_title("the") is None and a.find_title("x") is None
    assert a.find_title("Toy Story").title == "Toy Story"


def test_search_dangal_but_not_sad_ending(seeded_service):
    r = make_search(seeded_service).search("Dangal but not with a sad ending")
    assert r.intent.seeds[0].title == "Dangal" and r.intent.avoid == ["sad_ending"]
    assert r.hits and all(h.movie.title != "Dangal" for h in r.hits)
    assert not any("aren't stored" in n or "estimated" in n for n in r.notes)  # no caveat note on results
    assert all(h.risk < 0.7 for h in r.hits)


def test_avoid_removes_obviously_tragic_films(seeded_service):
    r = make_search(seeded_service).search("emotional drama but no tragedy, no sad ending", k=30)
    titles = {h.movie.title for h in r.hits}
    assert "Schindler's List" not in titles and "Titanic" not in titles


def test_language_and_genre_filters_are_hard(seeded_service):
    r = make_search(seeded_service).search("bollywood comedy", k=30)
    assert r.hits
    assert all(h.movie.language == "hi" and "Comedy" in h.movie.genres for h in r.hits)


def test_excluded_genre_never_appears(seeded_service):
    r = make_search(seeded_service).search("thriller but not horror", k=40)
    assert r.hits and all("Horror" not in h.movie.genres for h in r.hits)


def test_year_filter(seeded_service):
    r = make_search(seeded_service).search("action movies after 2015", k=30)
    assert r.hits and all(h.movie.year >= 2015 for h in r.hits)


def test_requested_scary_mood_is_not_wiped_out_by_violence_filter(seeded_service):
    r = make_search(seeded_service).search("scary but not too violent", k=10)
    assert any("Horror" in h.movie.genres for h in r.hits)


def test_one_per_franchise_in_assistant_results(seeded_service):
    r = make_search(seeded_service).search("superhero action", k=30)
    names = [h.movie.collection_name for h in r.hits if h.movie.collection_name]
    assert len(names) == len(set(names))


def test_unresolved_title_is_reported_and_search_still_returns_something(seeded_service):
    r = make_search(seeded_service).search("something like Shiddat but feel good")
    assert r.intent.seeds == [] and r.hits
    assert "feel_good" in r.intent.moods


def test_nonsense_and_empty_queries_do_not_crash(seeded_service):
    a = make_search(seeded_service)
    assert a.search("   ").hits == []
    assert isinstance(a.search("asdkjh qwoeiu zzzz").hits, list)
    assert isinstance(a.search("'; DROP TABLE movies; --").hits, list)
    assert seeded_service.repo.count() > 0


def test_ai_parse_is_used_when_available_and_counted(seeded_service):
    c = claude(FakeResp(text=json.dumps({"title_phrases": ["Dangal"], "avoid": ["sad_ending"]})),
               FakeResp(text=json.dumps({"results": []})))
    lim = UsageLimiter(10)
    r = make_search(seeded_service, c, lim).search("Dangal but not sad")
    assert r.ai_used and r.intent.source == "claude" and lim.remaining == 8  # parse + review


def test_ai_failure_falls_back_to_rules_with_note(seeded_service):
    r = make_search(seeded_service, claude(FakeResp(500))).search("Dangal but not with a sad ending")
    assert not r.ai_used and r.intent.source == "rules" and r.hits
    assert any("unavailable" in n for n in r.notes)


def test_daily_limit_stops_ai_calls(seeded_service):
    lim = UsageLimiter(0)
    c = claude()  # no responses queued: any call would raise IndexError
    r = make_search(seeded_service, c, lim).search("Dangal but not sad")
    assert not r.ai_used and r.hits and any("limit" in n.lower() for n in r.notes)


def test_use_ai_false_skips_claude(seeded_service):
    c = claude()
    r = make_search(seeded_service, c, UsageLimiter(5)).search("feel good comedy", use_ai=False)
    assert not r.ai_used and r.hits


def test_claude_review_can_remove_clearly_bad_suggestions(seeded_service):
    plain = make_search(seeded_service).search("Dangal but not with a sad ending", k=12, use_ai=False)
    victim = plain.hits[0].movie
    parsed = FakeResp(text=json.dumps({"title_phrases": ["Dangal"], "avoid": ["sad_ending"]}))
    review = FakeResp(text=json.dumps({"results": [{"id": victim.id, "verdict": "bad", "note": "sad ending"}]}))
    r = make_search(seeded_service, claude(parsed, review), UsageLimiter(10)).search("Dangal but not sad", k=12)
    assert victim.id not in [h.movie.id for h in r.hits]
    assert any("removed" in n for n in r.notes)


def test_title_missing_from_catalog_is_imported_from_tmdb_then_used_as_seed(seeded_repo, embedder):
    """'Shiddat but not with a sad ending' when Shiddat isn't stored yet."""
    from cineiq.services import MovieService
    from test_tmdb_client import RAW
    from test_validation_ingestion_service import StubClient

    raw = dict(RAW, id=777, title="Shiddat", release_date="2021-10-01", belongs_to_collection=None,
               original_language="hi", vote_count=900,
               overview="A passionate love story where two people risk everything for each other.")
    stub = StubClient(details={777: raw}, search=[{"id": 777, "title": "Shiddat", "release_date": "2021-10-01",
                                                   "popularity": 10}])
    svc = MovieService(seeded_repo, embedder, stub)
    svc.ensure_embeddings()
    assert seeded_repo.search("shiddat") == []
    r = AssistantSearch(svc).search("movie shiddat but not with sad ending")
    assert [s.title for s in r.intent.seeds] == ["Shiddat"]
    assert seeded_repo.search("shiddat")[0].language == "hi"
    assert r.hits and all(h.movie.title != "Shiddat" for h in r.hits)
    assert r.intent.avoid == ["sad_ending"]


@pytest.mark.parametrize(
    "text",
    ["feel good comedy but not violent", "romantic but no tragedy", "scary but not too violent",
     "bollywood thriller but not sad", "thriller after 2010 but without gore"],
)
def test_descriptions_before_but_are_not_mistaken_for_titles(text):
    assert parser().parse(text).title_phrases == []


def test_unknown_name_before_but_is_treated_as_a_title_candidate():
    i = parser().parse("movie shiddat but not with sad ending")
    assert i.title_phrases == ["shiddat"] and i.avoid == ["sad_ending"]
    assert parser().parse("jawan but without violence").title_phrases == ["jawan"]


def test_unknown_name_alone_gives_a_clear_message_not_a_guess(seeded_service):
    r = make_search(seeded_service).search("zorbaxx but not with sad ending")
    assert r.intent.unresolved_titles == ["zorbaxx"] and r.hits == []
    assert any("zorbaxx" in n and "couldn't find" in n for n in r.notes)
    assert "zorbaxx" not in r.intent.free_text  # never embedded as if it described a story


def test_unknown_name_plus_a_real_description_still_searches_on_the_description(seeded_service):
    r = make_search(seeded_service).search("zorbaxx but feel good bollywood comedy")
    assert r.intent.unresolved_titles == ["zorbaxx"] and r.hits
    assert all(h.movie.language == "hi" for h in r.hits)


# ------------------------------------------------------------- try-button examples
def test_example_pool_is_big_unique_and_picks_are_random_but_valid():
    import random as _random

    from cineiq.assistant import EXAMPLES, pick_examples

    assert len(EXAMPLES) >= 18 and len(set(EXAMPLES)) == len(EXAMPLES)
    a, b = pick_examples(6, _random.Random(1)), pick_examples(6, _random.Random(2))
    assert len(a) == len(set(a)) == 6 and set(a) <= set(EXAMPLES) and a != b
    assert len(pick_examples(500)) == len(EXAMPLES)  # asking for more than exist is fine


@pytest.mark.parametrize("example", __import__("cineiq.assistant", fromlist=["EXAMPLES"]).EXAMPLES)
def test_every_try_button_is_understood_and_returns_results(seeded_service, example):
    r = make_search(seeded_service).search(example, k=10, use_ai=False)
    assert r.intent.understood_anything, example
    assert r.hits, f"'{example}' returned nothing; notes={r.notes}"


# ---------------------------------------------- "like <romance>" must not return horror on top
def _romance_vs_horror_service(repo, embedder):
    from cineiq.services import MovieService

    base = "A passionate young man falls deeply in love and fights for his beloved against everything."
    rows = [
        ("Pyaar Ki Kahani", ["Drama", "Romance"], base),
        # horror whose plot text overlaps the seed's wording a lot (what a pure text-similarity ranking rewards)
        ("Raat Ka Bhoot", ["Horror", "Thriller"],
         "A passionate young man falls deeply in love and a demon possesses his beloved against everything."),
        ("Dil Ka Safar", ["Drama", "Romance"], "Two lovers meet in a small town and slowly build a gentle relationship."),
        ("Mohabbat Ke Rang", ["Romance", "Drama"], "A shy painter and a singer discover affection during one long monsoon."),
        ("Ishq Ka Mausam", ["Romance", "Comedy"], "Neighbours bicker, laugh and gradually realise they are made for each other."),
    ]
    for title, genres, overview in rows:
        repo.upsert(make_movie(title, 2021, genres=genres, overview=overview, language="hi", vote_average=7.0,
                               vote_count=500, cast=[], keywords=[], director=""))
    svc = MovieService(repo, embedder)
    svc.ensure_embeddings()
    return svc


def test_like_a_romance_does_not_put_a_horror_film_on_top(repo, embedder):
    svc = _romance_vs_horror_service(repo, embedder)
    r = make_search(svc).search("movies like Pyaar Ki Kahani but not with sad ending", k=5, use_ai=False)
    assert r.intent.seeds[0].title == "Pyaar Ki Kahani"
    titles = [h.movie.title for h in r.hits]
    assert titles[0] != "Raat Ka Bhoot", titles
    assert titles.index("Raat Ka Bhoot") > titles.index("Dil Ka Safar")  # a real romance beats the horror


def test_results_explain_which_genres_they_share_with_the_movie_you_named(repo, embedder):
    svc = _romance_vs_horror_service(repo, embedder)
    r = make_search(svc).search("movies like Pyaar Ki Kahani", k=5, use_ai=False)
    top = r.hits[0]
    assert any("genres in common" in x and "Romance" in x for x in top.reasons), top.reasons


def test_unknown_title_is_not_matched_as_gibberish_against_lookalike_titles(repo, embedder):
    """Regression: an unknown 'Shiddat' must not turn into 'whatever title has similar letters'."""
    svc = _romance_vs_horror_service(repo, embedder)
    repo.upsert(make_movie("Shaitaan", 2024, genres=["Horror", "Thriller"], language="hi", vote_count=900))
    svc.ensure_embeddings()
    r = make_search(svc).search("shiddat with no sad ending", k=5, use_ai=False)
    assert r.intent.unresolved_titles == ["shiddat"]
    assert r.hits == []  # nothing to base a recommendation on, so say so instead of guessing
    assert any("shiddat" in n.lower() and "couldn't find" in n.lower() for n in r.notes)
