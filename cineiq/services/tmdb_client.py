"""Thin TMDB v3 client with retries, 429 handling and parsing into our Movie model."""
from __future__ import annotations

import time
from typing import Any, Callable

import requests

from ..database.models import Movie, Provider, WatchInfo


class TMDBError(RuntimeError):
    pass


# TMDB's TV genres include combined names ("Action & Adventure"); split them into the movie-style names
# the rest of the app (filters, assistant, recommender) already uses.
TV_GENRE_MAP: dict[str, list[str]] = {
    "Action & Adventure": ["Action", "Adventure"],
    "Sci-Fi & Fantasy": ["Science Fiction", "Fantasy"],
    "War & Politics": ["War"],
}


class TMDBClient:
    BASE = "https://api.themoviedb.org/3"

    def __init__(
        self,
        api_key: str,
        session: requests.Session | None = None,
        max_retries: int = 3,
        backoff: float = 0.6,
        sleep: Callable[[float], None] = time.sleep,
        timeout: float = 10.0,
        min_interval: float = 0.0,
    ) -> None:
        if not api_key:
            raise TMDBError("A TMDB API key or read-access token is required.")
        self._key = api_key.strip()
        self._session = session or requests.Session()
        self._max_retries = max_retries
        self._backoff = backoff
        self._sleep = sleep
        self._timeout = timeout
        self._min_interval = min_interval  # seconds between calls; keeps bulk imports polite
        self._last_call = 0.0

    def _throttle(self) -> None:
        if self._min_interval <= 0:
            return
        wait = self._min_interval - (time.monotonic() - self._last_call)
        if wait > 0:
            self._sleep(wait)
        self._last_call = time.monotonic()

    # ------------------------------------------------------------------ core
    def _get(self, path: str, **params: Any) -> dict:
        headers = {"Accept": "application/json"}
        if len(self._key) > 40:  # v4 "read access token" (a long JWT) -> bearer auth
            headers["Authorization"] = f"Bearer {self._key}"
        else:  # v3 API key
            params["api_key"] = self._key

        last_error = "unknown error"
        for attempt in range(self._max_retries + 1):
            self._throttle()
            try:
                resp = self._session.get(
                    f"{self.BASE}{path}", params=params, headers=headers, timeout=self._timeout
                )
            except requests.RequestException as exc:
                last_error = f"network error: {exc}"
            else:
                if resp.status_code == 200:
                    return resp.json()
                if resp.status_code == 401:
                    raise TMDBError("TMDB rejected the API key (401).")
                if resp.status_code == 404:
                    raise TMDBError(f"TMDB resource not found: {path}")
                if resp.status_code == 429 or resp.status_code >= 500:
                    last_error = f"HTTP {resp.status_code}"
                    retry_after = resp.headers.get("Retry-After")
                    if retry_after and retry_after.isdigit() and attempt < self._max_retries:
                        self._sleep(min(float(retry_after), 10.0))
                        continue
                else:
                    raise TMDBError(f"TMDB returned HTTP {resp.status_code} for {path}")
            if attempt < self._max_retries:
                self._sleep(self._backoff * (2**attempt))  # exponential backoff
        raise TMDBError(f"TMDB request failed after {self._max_retries + 1} attempts ({last_error}).")

    # ------------------------------------------------------------- endpoints
    def search_movies(self, query: str, year: int | None = None, page: int = 1) -> list[dict]:
        params: dict[str, Any] = {"query": query, "page": page, "include_adult": "false"}
        if year:
            params["year"] = year
        return self._get("/search/movie", **params).get("results", [])

    def search_series(self, query: str, year: int | None = None, page: int = 1) -> list[dict]:
        params: dict[str, Any] = {"query": query, "page": page, "include_adult": "false"}
        if year:
            params["first_air_date_year"] = year
        return self._get("/search/tv", **params).get("results", [])

    def discover_series(self, page: int = 1, **filters: Any) -> list[dict]:
        """Like `discover`, for TV series (most-voted first)."""
        params: dict[str, Any] = {"page": page, "include_adult": "false", "sort_by": "vote_count.desc"}
        params.update(filters)
        return self._get("/discover/tv", **params).get("results", [])

    def popular(self, page: int = 1) -> list[dict]:
        return self._get("/movie/popular", page=page).get("results", [])

    def discover(self, page: int = 1, **filters: Any) -> list[dict]:
        """Browse the catalog, most-voted first by default.

        Example filters: with_original_language="hi", **{"vote_count.gte": 50}
        TMDB serves at most 500 pages (10,000 movies) per query.
        """
        params: dict[str, Any] = {"page": page, "include_adult": "false", "sort_by": "vote_count.desc"}
        params.update(filters)
        return self._get("/discover/movie", **params).get("results", [])

    def get_movie(self, tmdb_id: int) -> dict:
        return self._get(f"/movie/{tmdb_id}", append_to_response="credits,keywords")

    def get_series(self, tmdb_id: int) -> dict:
        return self._get(f"/tv/{abs(tmdb_id)}", append_to_response="aggregate_credits,keywords")

    def get_title(self, stored_id: int) -> Movie:
        """Fetch and parse by the id we store: negative = TV series, positive = movie."""
        if stored_id < 0:
            return self.parse_series(self.get_series(stored_id))
        return self.parse_movie(self.get_movie(stored_id))

    def get_watch_providers(self, tmdb_id: int, region: str = "IN") -> WatchInfo:
        """Where to watch in one country. Data comes from JustWatch (credit required by TMDB).

        Accepts the id as stored: a negative id means a TV series.
        """
        kind = "tv" if tmdb_id < 0 else "movie"
        raw = self._get(f"/{kind}/{abs(tmdb_id)}/watch/providers").get("results", {})
        return self.parse_watch_providers(raw, region)

    @staticmethod
    def parse_watch_providers(results: dict, region: str) -> WatchInfo:
        entry = results.get(region.upper()) or {}

        def providers(key: str) -> list[Provider]:
            items = sorted(entry.get(key, []), key=lambda p: p.get("display_priority", 999))
            return [Provider(p["provider_name"], p.get("logo_path")) for p in items if p.get("provider_name")]

        return WatchInfo(
            region=region.upper(),
            link=entry.get("link"),
            stream=providers("flatrate"),
            free=providers("free") + providers("ads"),
            rent=providers("rent"),
            buy=providers("buy"),
        )

    # --------------------------------------------------------------- parsing
    @staticmethod
    def parse_series(raw: dict) -> Movie:
        first_air = (raw.get("first_air_date") or "")[:4]
        credits = raw.get("aggregate_credits") or raw.get("credits") or {}
        cast = [c["name"] for c in sorted(credits.get("cast", []), key=lambda c: c.get("order", 999))][:6]
        kw = (raw.get("keywords") or {}).get("results", [])  # TV keywords come under "results"
        creators = [c["name"] for c in raw.get("created_by", []) if c.get("name")]
        genres: list[str] = []
        for g in raw.get("genres", []):
            for name in TV_GENRE_MAP.get(g["name"], [g["name"]]):
                if name not in genres:
                    genres.append(name)
        return Movie(
            title=(raw.get("name") or "").strip(),
            year=int(first_air) if first_air.isdigit() else None,
            overview=(raw.get("overview") or "").strip(),
            genres=genres,
            keywords=[k["name"] for k in kw][:12],
            cast=cast,
            director=", ".join(dict.fromkeys(creators)),  # for a series this is the creator(s)
            tmdb_id=-int(raw["id"]) if raw.get("id") is not None else None,  # negated, see Movie docstring
            vote_average=raw.get("vote_average"),
            vote_count=raw.get("vote_count"),
            popularity=raw.get("popularity"),
            poster_path=raw.get("poster_path"),
            language=raw.get("original_language") or "",
            media_type="series",
            seasons=raw.get("number_of_seasons"),
            episodes=raw.get("number_of_episodes"),
            source="tmdb",
        )

    @staticmethod
    def parse_movie(raw: dict) -> Movie:
        release = (raw.get("release_date") or "")[:4]
        credits = raw.get("credits") or {}
        directors = [c["name"] for c in credits.get("crew", []) if c.get("job") == "Director"]
        cast = [c["name"] for c in sorted(credits.get("cast", []), key=lambda c: c.get("order", 999))][:6]
        kw = (raw.get("keywords") or {}).get("keywords", [])
        coll = raw.get("belongs_to_collection") or {}
        return Movie(
            title=(raw.get("title") or "").strip(),
            year=int(release) if release.isdigit() else None,
            overview=(raw.get("overview") or "").strip(),
            genres=[g["name"] for g in raw.get("genres", [])],
            keywords=[k["name"] for k in kw][:12],
            cast=cast,
            director=", ".join(dict.fromkeys(directors)),
            collection_id=coll.get("id"),
            collection_name=coll.get("name"),
            tmdb_id=raw.get("id"),
            vote_average=raw.get("vote_average"),
            vote_count=raw.get("vote_count"),
            popularity=raw.get("popularity"),
            poster_path=raw.get("poster_path"),
            language=raw.get("original_language") or "",
            source="tmdb",
        )
