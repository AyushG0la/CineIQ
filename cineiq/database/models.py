from __future__ import annotations

from dataclasses import dataclass, field

POSTER_BASE = "https://image.tmdb.org/t/p/w342"
LOGO_BASE = "https://image.tmdb.org/t/p/w92"


@dataclass
class Movie:
    """A movie or a TV series (`media_type`). For a series, `director` holds the creator(s).

    TMDB numbers movies and series separately (movie 1399 and series 1399 are different titles), so a series'
    TMDB id is stored negated: -1399. `api_id` gives the real id to send to TMDB.
    """

    title: str
    year: int | None = None
    overview: str = ""
    genres: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)
    cast: list[str] = field(default_factory=list)
    director: str = ""
    collection_id: int | None = None
    collection_name: str | None = None
    tmdb_id: int | None = None
    vote_average: float | None = None
    vote_count: int | None = None
    popularity: float | None = None
    poster_path: str | None = None
    language: str = ""  # TMDB original_language code: "en", "hi", "ko", ...
    media_type: str = "movie"  # "movie" or "series"
    seasons: int | None = None
    episodes: int | None = None
    source: str = "seed"
    needs_review: bool = False
    review_reason: str = ""
    id: int | None = None

    @property
    def is_series(self) -> bool:
        return self.media_type == "series"

    @property
    def api_id(self) -> int | None:
        """The id TMDB knows this title by (series ids are stored negated, see the class docstring)."""
        return abs(self.tmdb_id) if self.tmdb_id is not None else None

    @property
    def kind_label(self) -> str:
        return "Series" if self.is_series else "Movie"

    @property
    def directors(self) -> list[str]:
        return [d.strip() for d in self.director.split(",") if d.strip()]

    @property
    def poster_url(self) -> str | None:
        return f"{POSTER_BASE}{self.poster_path}" if self.poster_path else None

    @property
    def label(self) -> str:
        return f"{self.title} ({self.year})" if self.year else self.title


@dataclass
class Provider:
    name: str
    logo_path: str | None = None

    @property
    def logo_url(self) -> str | None:
        return f"{LOGO_BASE}{self.logo_path}" if self.logo_path else None


@dataclass
class WatchInfo:
    """Where a movie can be watched in one country (data from JustWatch, via TMDB)."""

    region: str
    link: str | None = None
    stream: list[Provider] = field(default_factory=list)  # included with a subscription
    free: list[Provider] = field(default_factory=list)  # free / ad-supported
    rent: list[Provider] = field(default_factory=list)
    buy: list[Provider] = field(default_factory=list)

    @property
    def available(self) -> bool:
        return bool(self.stream or self.free or self.rent or self.buy)
