"""SearchIntent (what the viewer wants) and the offline rule-based parser that produces it."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Callable

from ..database.models import Movie
from .vocab import AVOID, GENRE_WORDS, HAPPY_ENDING_PHRASES, LANGUAGE_WORDS, MOODS


@dataclass
class SearchIntent:
    query: str = ""
    title_phrases: list[str] = field(default_factory=list)  # reference movies the viewer named
    seeds: list[Movie] = field(default_factory=list)  # ...resolved against the catalog
    unresolved_titles: list[str] = field(default_factory=list)  # ...that we couldn't find
    moods: list[str] = field(default_factory=list)
    genres_include: list[str] = field(default_factory=list)
    genres_exclude: list[str] = field(default_factory=list)
    avoid: list[str] = field(default_factory=list)
    languages: list[str] = field(default_factory=list)
    media_type: str | None = None  # "movie", "series", or None for both
    year_min: int | None = None
    year_max: int | None = None
    free_text: str = ""
    source: str = "rules"  # "rules" or "claude"

    def semantic_text(self) -> str:
        """What gets embedded and compared with every movie."""
        parts = [MOODS[m].description for m in self.moods if m in MOODS]
        if self.free_text:
            parts.append(self.free_text)
        return " ".join(parts)

    @property
    def understood_anything(self) -> bool:
        return bool(
            self.title_phrases or self.moods or self.genres_include or self.genres_exclude or self.avoid
            or self.languages or self.year_min or self.year_max or self.free_text or self.media_type
        )


_NEGATORS = frozenset(
    "not no without never avoid dont don't nothing non isnt isn't wont won't less nor nope".split()
)
_FILLERS = frozenset(
    "movie movies film films show me suggest recommend find give i want need to watch something anything a an "
    "some good best please can you like similar name called titled looking for is there any of kind type same "
    "it that one ones my us we are be would could should with about from but and or the in on at as so very "
    "really too much more most ending ends end who what which series tv web episodes season seasons".split()
)
_MARKER_RE = re.compile(
    r"\b(?:but|however|except|although|though|yet|without|not|no|with|minus|that|which|where)\b|[,;]"
)
_LIKE_RE = re.compile(r"\b(?:like|similar to|similar|same as|reminds? me of|in the style of)\s+(.+)")


def _pattern(phrase: str) -> re.Pattern:
    return re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)")


_MOOD_TRIGGERS = [(key, _pattern(t), t) for key, m in MOODS.items() for t in m.triggers]
_AVOID_TRIGGERS = [(key, _pattern(t), t) for key, a in AVOID.items() for t in a.triggers]
_HAPPY_RE = [(_pattern(p), p) for p in HAPPY_ENDING_PHRASES]
_GENRE_TRIGGERS = [(_pattern(w), w, g) for w, g in sorted(GENRE_WORDS.items(), key=lambda kv: -len(kv[0]))]
_LANG_TRIGGERS = [(_pattern(w), w, c) for w, c in sorted(LANGUAGE_WORDS.items(), key=lambda kv: -len(kv[0]))]

_SERIES_RE = re.compile(
    r"(?<!\w)(?:web ?series|tv series|tv shows?|tv|series|mini-?series|mini series|sitcoms?|shows"
    r"|show(?!\s+(?:me|us|them|you|something|some|a|an|the)\b)|anime series|seasons?|episodes?"
    r"|binge[- ]?worthy|binge)(?!\w)"
)
_MOVIE_RE = re.compile(r"(?<!\w)(?:movies?|films?)(?!\w)")
_DECADE_RE = re.compile(r"(?<!\w)(?:(19|20)(\d)0s|'?(\d)0s)(?!\w)")
_AFTER_RE = re.compile(r"\b(?:after|since|from|newer than|later than)\s+((?:19|20)\d{2})\b")
_BEFORE_RE = re.compile(r"\b(?:before|older than|earlier than|until|till)\s+((?:19|20)\d{2})\b")
_RECENT_RE = re.compile(r"\b(?:latest|recent|recently released|newest|new releases?)\b")
_CLASSIC_RE = re.compile(r"\b(?:old classics?|classics?|vintage|old movies?|old school)\b")


def _recognized(text: str) -> bool:
    """Does the text contain any word we understand as a mood, genre, language, year or avoid-phrase?"""
    triggers = (
        [p for _, p, _ in _MOOD_TRIGGERS] + [p for _, p, _ in _AVOID_TRIGGERS] + [p for p, _ in _HAPPY_RE]
        + [p for p, _, _ in _GENRE_TRIGGERS] + [p for p, _, _ in _LANG_TRIGGERS]
        + [_DECADE_RE, _AFTER_RE, _BEFORE_RE, _RECENT_RE, _CLASSIC_RE, _SERIES_RE]
    )
    return any(p.search(text) for p in triggers)


def negated(text: str, start: int) -> bool:
    """Is the phrase starting at `start` preceded (within 3 words) by a negation?"""
    words = re.findall(r"[a-z']+", text[max(0, start - 40) : start])[-3:]
    return any(w in _NEGATORS or w.endswith("n't") for w in words)


def clean_phrase(s: str) -> str:
    s = re.sub(r"[^\w\s'’:-]", " ", s.lower().replace("’", "'"))
    words = s.split()
    while words and words[0] in _FILLERS:
        words.pop(0)
    while words and words[-1] in _FILLERS:
        words.pop()
    return " ".join(words)


class RuleBasedParser:
    """Understands requests like "movie shiddat but not with sad ending" without any AI service.

    `find_title(phrase)` should return a catalog Movie (or None); it lets the parser tell a movie
    name apart from other words.
    """

    def __init__(self, find_title: Callable[[str], Movie | None]) -> None:
        self.find_title = find_title

    # ------------------------------------------------------------- titles
    def _title_phrases(self, text: str) -> list[str]:
        like = _LIKE_RE.search(text)
        if like:
            segment = like.group(1)
            cut = _MARKER_RE.search(segment)
            segment = clean_phrase(segment[: cut.start()] if cut else segment)
            if not segment:
                return []
            if self.find_title(segment):
                return [segment]
            parts = [clean_phrase(p) for p in re.split(r"\band\b|,|&", segment)]
            parts = [p for p in parts if p]
            return parts or [segment]
        whole = clean_phrase(text)
        if whole and self.find_title(whole):
            return [whole]
        cut = _MARKER_RE.search(text)
        head = clean_phrase(text[: cut.start()]) if cut else ""
        if head and self.find_title(head):
            return [head]
        # "shiddat but not sad": the part before "but" is probably a movie name we don't have yet,
        # unless it is made of mood / genre / language words (then it's a description, not a title).
        if head and len(head.split()) <= 5 and not _recognized(head):
            return [head]
        return []

    # -------------------------------------------------------------- parse
    def parse(self, query: str, today_year: int | None = None) -> SearchIntent:
        today_year = today_year or date.today().year
        text = " ".join(query.lower().replace("’", "'").split())
        intent = SearchIntent(query=query)
        intent.title_phrases = self._title_phrases(text)

        analysis = text
        for phrase in intent.title_phrases:
            analysis = analysis.replace(phrase, " ", 1)
        matched: list[re.Pattern] = []

        def add(lst: list, item) -> None:
            if item not in lst:
                lst.append(item)

        for key, pat, _ in _MOOD_TRIGGERS:
            for m in pat.finditer(analysis):
                matched.append(pat)
                if negated(analysis, m.start()):
                    if MOODS[key].avoid_if_negated:
                        add(intent.avoid, MOODS[key].avoid_if_negated)
                else:
                    add(intent.moods, key)
        for key, pat, _ in _AVOID_TRIGGERS:
            for m in pat.finditer(analysis):
                if negated(analysis, m.start()):
                    matched.append(pat)
                    add(intent.avoid, key)
        for pat, _ in _HAPPY_RE:
            if pat.search(analysis):
                matched.append(pat)
                add(intent.avoid, "sad_ending")
        # Longest phrases first, and each match is blanked out (same length, so positions stay valid) so a
        # shorter phrase inside it can't match again: "south indian" must not also trigger "indian".
        genre_text = analysis
        for pat, _, genres in _GENRE_TRIGGERS:
            for m in list(pat.finditer(genre_text)):
                matched.append(pat)
                target = intent.genres_exclude if negated(genre_text, m.start()) else intent.genres_include
                for g in genres:
                    add(target, g)
                genre_text = genre_text[: m.start()] + " " * (m.end() - m.start()) + genre_text[m.end() :]
        lang_text = analysis
        for pat, _, codes in _LANG_TRIGGERS:
            for m in list(pat.finditer(lang_text)):
                matched.append(pat)
                if not negated(lang_text, m.start()):
                    for c in codes:
                        add(intent.languages, c)
                lang_text = lang_text[: m.start()] + " " * (m.end() - m.start()) + lang_text[m.end() :]
        # a genre both included and excluded (e.g. "romantic but no romance") keeps the exclusion
        intent.genres_include = [g for g in intent.genres_include if g not in intent.genres_exclude]

        self._years(analysis, intent, today_year, matched)
        self._media_type(analysis, intent, matched)

        leftover = analysis
        for pat in matched:
            leftover = pat.sub(" ", leftover)
        words = [w for w in re.findall(r"[a-z0-9']+", leftover) if w not in _FILLERS and w not in _NEGATORS]
        if len(words) >= 2:
            intent.free_text = " ".join(words)
        if not intent.understood_anything and query.strip():
            intent.free_text = query.strip()
        return intent

    @staticmethod
    def _media_type(text: str, intent: SearchIntent, matched: list) -> None:
        """"series", "web series", "tv show" -> series; "movie", "film" -> movie. "not a series" flips it."""
        wanted: set[str] = set()
        for pat, kind, other in ((_SERIES_RE, "series", "movie"), (_MOVIE_RE, "movie", "series")):
            for m in pat.finditer(text):
                matched.append(pat)
                wanted.add(other if negated(text, m.start()) else kind)
        if len(wanted) == 1:  # both mentioned ("movies or series") means no restriction
            intent.media_type = wanted.pop()

    @staticmethod
    def _years(text: str, intent: SearchIntent, today_year: int, matched: list) -> None:
        m = _DECADE_RE.search(text)
        if m:
            if m.group(1):
                start = int(m.group(1) + m.group(2) + "0")
            else:
                n = int(m.group(3) + "0")
                start = 1900 + n if n >= 30 else 2000 + n
            intent.year_min, intent.year_max = start, start + 9
            matched.append(_DECADE_RE)
        m = _AFTER_RE.search(text)
        if m:
            intent.year_min = int(m.group(1))
            matched.append(_AFTER_RE)
        m = _BEFORE_RE.search(text)
        if m:
            intent.year_max = int(m.group(1))
            matched.append(_BEFORE_RE)
        if _RECENT_RE.search(text) and intent.year_min is None:
            intent.year_min = today_year - 4
            matched.append(_RECENT_RE)
        if _CLASSIC_RE.search(text) and intent.year_max is None:
            intent.year_max = 1989
            matched.append(_CLASSIC_RE)
