"""Natural-language movie search: "Shiddat but not with a sad ending", "feel good bollywood comedy"."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np

from ..database.models import Movie
from ..database.repository import normalize_title
from ..recommender.franchise import apply_franchise_rules
from ..services.movie_service import MovieService
from ..services.tmdb_client import TMDBError
from .intent import RuleBasedParser, SearchIntent
from .limits import UsageLimiter
from .llm import AssistantError, ClaudeAssistant, Review
from .vocab import AVOID, LANGUAGE_NAMES, MOODS

RISK_DROP = 0.7  # movies at least this likely to contain what the viewer wants to avoid are removed
RISK_WEIGHT = 0.6

# "Movies like X": a candidate with a very different tone is pushed down unless the viewer asked for it.
SEED_CLASH = {"Horror": 0.30, "War": 0.15, "Western": 0.15, "Documentary": 0.15, "Animation": 0.10}
NO_SHARED_GENRE_PENALTY = 0.25
SAME_LANGUAGE_BONUS = 0.05
SAME_TYPE_BONUS = 0.08  # "like Breaking Bad" lists series first, unless the viewer said "movies like ..."


@dataclass
class Hit:
    movie: Movie
    score: float
    reasons: list[str] = field(default_factory=list)
    risk: float = 0.0
    review: Review | None = None


@dataclass
class SearchResult:
    intent: SearchIntent
    hits: list[Hit]
    notes: list[str] = field(default_factory=list)
    ai_used: bool = False
    removed_for_risk: int = 0


def _unit(x: np.ndarray) -> np.ndarray:
    if x.size == 0:
        return x
    lo, hi = float(x.min()), float(x.max())
    return (x - lo) / (hi - lo) if hi - lo > 1e-9 else np.zeros_like(x)


class AssistantSearch:
    def __init__(
        self,
        service: MovieService,
        claude: ClaudeAssistant | None = None,
        limiter: UsageLimiter | None = None,
    ) -> None:
        self.service = service
        self.claude = claude
        self.limiter = limiter
        self._rules = RuleBasedParser(self.find_title)
        self._tokens: dict[int, frozenset[str]] = {}
        self._avoid_vecs: dict[str, np.ndarray] = {}

    @property
    def ai_available(self) -> bool:
        return self.claude is not None and (self.limiter is None or self.limiter.can())

    # ---------------------------------------------------------------- titles
    def find_title(
        self, phrase: str, import_from_tmdb: bool = False, media_type: str | None = None
    ) -> Movie | None:
        """Catalog lookup by title (movies and series). Exact (normalized) match wins; a prefix match is
        accepted only if unique."""
        wanted = normalize_title(phrase)
        if len(wanted) < 2:
            return None
        found = self.service.repo.search(phrase, limit=8)
        if media_type:
            found = [m for m in found if m.media_type == media_type]
        exact = [m for m in found if normalize_title(m.title) == wanted]
        if exact:
            return max(exact, key=lambda m: m.vote_count or 0)
        prefix = [m for m in found if normalize_title(m.title).startswith(wanted + " ")]
        if len(prefix) == 1 and len(wanted) >= 4:
            return prefix[0]
        if import_from_tmdb and self.service.tmdb_enabled:
            try:
                cands = [
                    c for c in self.service.search_tmdb(phrase, media_type or "all")
                    if normalize_title(c.title) == wanted
                ]
                if cands:
                    return self.service.add_from_tmdb(cands[0].tmdb_id)
            except TMDBError:
                return None
        return None

    # ----------------------------------------------------------------- parse
    def parse(self, query: str, use_ai: bool = True) -> tuple[SearchIntent, bool, list[str], bool]:
        """Returns (intent, ai_used, notes, ai_failed). `ai_failed` tells the caller not to try Claude again."""
        notes: list[str] = []
        if use_ai and self.ai_available:
            try:
                intent = self.claude.parse(query)  # type: ignore[union-attr]
                if self.limiter:
                    self.limiter.record()
                if intent.understood_anything:
                    return intent, True, notes, False
            except AssistantError as exc:
                notes.append(f"AI helper unavailable ({exc}); used built-in understanding instead.")
                return self._rules.parse(query), False, notes, True
        elif use_ai and self.claude is not None:
            notes.append("Daily AI limit reached; used built-in understanding instead.")
        return self._rules.parse(query), False, notes, False

    # ---------------------------------------------------------------- search
    def search(self, query: str, k: int = 12, use_ai: bool = True) -> SearchResult:
        query = query.strip()[:300]
        intent, ai_used, notes, ai_failed = self.parse(query, use_ai)
        if not intent.understood_anything:
            return SearchResult(intent, [], ["Type what you feel like watching, e.g. “feel good Bollywood comedy”."])

        # resolve referenced titles against the catalog (and TMDB, if configured)
        for phrase in intent.title_phrases:
            movie = self.find_title(phrase, import_from_tmdb=True, media_type=intent.media_type)
            if movie:
                intent.seeds.append(movie)
            else:
                intent.unresolved_titles.append(phrase)
        for phrase in intent.unresolved_titles:
            hint = "" if self.service.tmdb_enabled else " Adding new titles needs a TMDB key."
            notes.append(
                f"I couldn't find a movie or series called “{phrase}”. Check the spelling, or describe what you want "
                f"(for example “romantic emotional Hindi movie”).{hint}"
            )
        has_signal = (
            intent.seeds or intent.moods or intent.genres_include or intent.languages
            or intent.year_min or intent.year_max or intent.free_text or intent.media_type
        )
        if intent.unresolved_titles and not has_signal:
            # An unknown name carries no meaning. Embedding it would just match look-alike titles
            # ("Shiddat" -> "Shaitaan"), so say so instead of guessing.
            return SearchResult(intent, [], notes, ai_used)
        if any(self.service.repo.get(s.id) and s.id not in self.service.get_recommender() for s in intent.seeds):
            self.service.ensure_embeddings()

        rec = self.service.get_recommender()
        if len(rec) == 0:
            return SearchResult(intent, [], ["The catalog isn't ready yet. Please try again in a moment."], ai_used)

        hits, removed = self._rank(intent, rec, k * 2 if ai_used or self.ai_available else k)
        if not hits:
            notes.append("Nothing matched all of that. Try fewer conditions.")

        if hits and intent.avoid and use_ai and not ai_failed and self.ai_available:
            ai_used = self._review(query, hits, notes) or ai_used
        return SearchResult(intent, hits[:k], notes, ai_used, removed)

    # ------------------------------------------------------------------ rank
    def _rank(self, intent: SearchIntent, rec, want: int) -> tuple[list[Hit], int]:
        ids, matrix, movies = rec.ids, rec.matrix, rec.movies
        seed_ids = {s.id for s in intent.seeds if s.id in rec}
        keep = []
        for row, mid in enumerate(ids):
            m = movies[mid]
            if mid in seed_ids:
                continue
            genres = set(m.genres)
            if intent.genres_exclude and genres & set(intent.genres_exclude):
                continue
            if intent.media_type and m.media_type != intent.media_type:
                continue
            if intent.languages and m.language not in intent.languages:
                continue
            if intent.year_min and (m.year is None or m.year < intent.year_min):
                continue
            if intent.year_max and (m.year is None or m.year > intent.year_max):
                continue
            if intent.genres_include and not intent.seeds and not (genres & set(intent.genres_include)):
                continue
            keep.append(row)
        if not keep:
            return [], 0
        rows = np.array(keep)
        sub = matrix[rows]

        signals: list[tuple[float, np.ndarray]] = []
        if seed_ids:
            # The same blend the Discover page uses (plot similarity + genres + keywords + cast + director
            # + year), not text similarity alone, so a romance's neighbours are romances rather than
            # whatever happens to share its wording.
            seed_scores = np.zeros(len(rows))
            for sid in seed_ids:
                full = rec.recommend(
                    sid, k=len(rec), one_per_franchise=False, exclude_seed_franchise=False
                )
                by_id = {x.movie.id: x.score for x in full}
                seed_scores += np.array([by_id.get(ids[r], 0.0) for r in rows])
            signals.append((0.7, _unit(seed_scores / len(seed_ids))))
        text = intent.semantic_text()
        if text:
            qvec = self.service.embedder.encode([text])[0]
            signals.append((0.3 if seed_ids else 1.0, _unit(sub @ qvec)))
        total_w = sum(w for w, _ in signals)
        base = sum(w * s for w, s in signals) / total_w if signals else np.zeros(len(rows))

        # small quality prior so well-rated films beat obscure ones when nothing else separates them
        quality = np.array(
            [
                (movies[ids[r]].vote_average or 6.0) / 10 if (movies[ids[r]].vote_count or 0) >= 50 else 0.5
                for r in rows
            ]
        )
        score = base * 0.85 + quality * 0.15

        boost = set(g for mk in intent.moods if mk in MOODS for g in MOODS[mk].boost_genres)
        risks = np.zeros(len(rows))
        wanted_genres = boost | set(intent.genres_include)  # never penalise a genre the viewer asked for
        for key in intent.avoid:
            risks = np.maximum(risks, self._risk(key, sub, [movies[ids[r]] for r in rows], wanted_genres))

        seed_movies = [x for x in intent.seeds if x.id in seed_ids]
        seed_genres = set().union(*(set(x.genres) for x in seed_movies)) if seed_movies else set()
        seed_lang = seed_movies[0].language if seed_movies else ""
        seed_type = seed_movies[0].media_type if seed_movies else ""

        hits: list[Hit] = []
        removed = 0
        for pos, r in enumerate(rows):
            m = movies[ids[r]]
            genres = set(m.genres)
            s = float(score[pos])
            reasons: list[str] = []
            if seed_ids:
                names = ", ".join(x.title for x in intent.seeds[:2])
                reasons.append(f"similar story and feel to {names}")
                common = genres & seed_genres
                if common:
                    reasons.append("genres in common: " + ", ".join(sorted(common)))
                elif seed_genres:
                    s -= NO_SHARED_GENRE_PENALTY  # nothing in common with the movie you named
                for clash, penalty in SEED_CLASH.items():  # e.g. horror next to a romance
                    if clash in genres and clash not in seed_genres and clash not in wanted_genres:
                        s -= penalty
                if seed_lang and not intent.languages and m.language == seed_lang:
                    s += SAME_LANGUAGE_BONUS
                if seed_type and not intent.media_type and m.media_type == seed_type:
                    s += SAME_TYPE_BONUS
            if intent.moods:
                reasons.append("mood: " + ", ".join(MOODS[x].label for x in intent.moods if x in MOODS))
                s += 0.08 * len(genres & boost) / max(len(boost), 1) * 3
            if intent.genres_include and genres & set(intent.genres_include):
                s += 0.1
                reasons.append("genre: " + ", ".join(sorted(genres & set(intent.genres_include))))
            if intent.languages:
                reasons.append(LANGUAGE_NAMES.get(m.language, m.language))
            risk = float(risks[pos])
            if risk >= RISK_DROP:
                removed += 1
                continue
            if intent.avoid:
                s -= RISK_WEIGHT * risk
                reasons.append(
                    "no strong signs of " + " or ".join(AVOID[a].label for a in intent.avoid if a in AVOID)
                )
            hits.append(Hit(m, max(0.0, min(1.0, s)), reasons, risk))
        hits.sort(key=lambda h: (-h.score, h.movie.title))
        if intent.seeds:
            hits = apply_franchise_rules(hits, intent.seeds[0], lambda h: h.movie, True, True)
        else:
            hits = apply_franchise_rules(hits, Movie(title="\0"), lambda h: h.movie, True, False)
        return hits[:want], removed

    # ------------------------------------------------------------------ risk
    def _tokens_for(self, m: Movie) -> frozenset[str]:
        t = self._tokens.get(m.id)
        if t is None:
            t = frozenset(re.findall(r"[a-z']+", f"{m.overview} {' '.join(m.keywords)}".lower()))
            self._tokens[m.id] = t
        return t

    def _risk(
        self, key: str, sub: np.ndarray, movies: list[Movie], exempt_genres: set[str] = frozenset()
    ) -> np.ndarray:
        """0..1 estimate that a movie contains what the viewer wants to avoid."""
        spec = AVOID.get(key)
        if spec is None:
            return np.zeros(len(movies))
        if key not in self._avoid_vecs:
            self._avoid_vecs[key] = self.service.embedder.encode([spec.text])[0]
        sem = _unit(sub @ self._avoid_vecs[key]) * 0.4
        out = np.zeros(len(movies))
        words = set(spec.words)
        for i, m in enumerate(movies):
            hits = len(self._tokens_for(m) & words)
            lenient = bool(set(m.genres) & set(spec.lenient_genres))
            lexical = min(0.6, hits * (0.12 if lenient else 0.2))
            genre = sum(spec.risk_genres.get(g, 0.0) for g in m.genres if g not in exempt_genres)
            out[i] = min(1.0, lexical + genre + sem[i])
        return out

    # ---------------------------------------------------------------- review
    def _review(self, query: str, hits: list[Hit], notes: list[str]) -> bool:
        top = hits[:12]
        try:
            verdicts = self.claude.review(query, [h.movie for h in top])  # type: ignore[union-attr]
        except AssistantError as exc:
            notes.append(f"AI double-check skipped ({exc}).")
            return False
        if self.limiter:
            self.limiter.record()
        dropped = 0
        for h in top:
            h.review = verdicts.get(h.movie.id)
        kept = [h for h in hits if not (h.review and h.review.verdict == "bad")]
        dropped = len(hits) - len(kept)
        hits[:] = kept
        if dropped:
            notes.append(f"AI double-check removed {dropped} suggestion(s) that clearly didn't fit.")
        return True
