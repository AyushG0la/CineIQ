"""All SQL lives here. The rest of the app never touches sqlite3 directly."""
from __future__ import annotations

import json
import re
import sqlite3
import threading
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from .models import Movie
from .schema import init_schema

_TEXT_FIELDS = ("title", "year", "overview", "genres", "keywords", "cast_names", "director")


def fts_query(raw: str) -> str:
    """Turn free text into a safe FTS5 query: every word is quoted and prefix-matched.

    "spider-man 2" -> '"spider"* "man"* "2"*'  (quotes make FTS5 operators harmless)
    """
    tokens = re.findall(r"\w+", raw, flags=re.UNICODE)
    return " ".join(f'"{t}"*' for t in tokens)


def normalize_title(title: str) -> str:
    return re.sub(r"[^\w]+", " ", title.lower(), flags=re.UNICODE).strip()


def _dumps(items: Sequence[str]) -> str:
    return json.dumps(list(items), ensure_ascii=False)


def _row_to_movie(r: sqlite3.Row) -> Movie:
    return Movie(
        id=r["id"],
        tmdb_id=r["tmdb_id"],
        title=r["title"],
        year=r["year"],
        overview=r["overview"] or "",
        genres=json.loads(r["genres"] or "[]"),
        keywords=json.loads(r["keywords"] or "[]"),
        cast=json.loads(r["cast_names"] or "[]"),
        director=r["director"] or "",
        collection_id=r["collection_id"],
        collection_name=r["collection_name"],
        vote_average=r["vote_average"],
        vote_count=r["vote_count"],
        popularity=r["popularity"],
        poster_path=r["poster_path"],
        language=r["language"] or "",
        media_type=r["media_type"] or "movie",
        seasons=r["seasons"],
        episodes=r["episodes"],
        source=r["source"],
        needs_review=bool(r["needs_review"]),
        review_reason=r["review_reason"] or "",
    )


def _movie_to_params(m: Movie) -> dict:
    return {
        "tmdb_id": m.tmdb_id,
        "title": m.title.strip(),
        "year": m.year,
        "overview": (m.overview or "").strip(),
        "genres": _dumps(m.genres),
        "keywords": _dumps(m.keywords),
        "cast_names": _dumps(m.cast),
        "director": m.director or "",
        "collection_id": m.collection_id,
        "collection_name": m.collection_name,
        "vote_average": m.vote_average,
        "vote_count": m.vote_count,
        "popularity": m.popularity,
        "poster_path": m.poster_path,
        "language": m.language or "",
        "media_type": m.media_type or "movie",
        "seasons": m.seasons,
        "episodes": m.episodes,
        "source": m.source,
        "needs_review": int(m.needs_review),
        "review_reason": m.review_reason or "",
    }


class MovieRepository:
    def __init__(self, path: str | Path = ":memory:") -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        init_schema(self._conn)

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # ------------------------------------------------------------------ reads
    def count(self) -> int:
        with self._lock:
            return self._conn.execute("SELECT COUNT(*) FROM movies").fetchone()[0]

    def get(self, movie_id: int) -> Movie | None:
        with self._lock:
            r = self._conn.execute("SELECT * FROM movies WHERE id = ?", (movie_id,)).fetchone()
        return _row_to_movie(r) if r else None

    def get_many(self, ids: Iterable[int]) -> list[Movie]:
        ids = list(ids)
        out: list[Movie] = []
        with self._lock:
            for i in range(0, len(ids), 500):  # stay under SQLite's variable limit
                chunk = ids[i : i + 500]
                q = ",".join("?" * len(chunk))
                rows = self._conn.execute(f"SELECT * FROM movies WHERE id IN ({q})", chunk).fetchall()
                out.extend(_row_to_movie(r) for r in rows)
        order = {mid: n for n, mid in enumerate(ids)}
        out.sort(key=lambda m: order[m.id])
        return out

    def all_movies(self) -> list[Movie]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM movies ORDER BY title COLLATE NOCASE").fetchall()
        return [_row_to_movie(r) for r in rows]

    def find_existing(self, m: Movie) -> Movie | None:
        """Match by TMDB id first, then by case-insensitive title + year."""
        with self._lock:
            row = None
            if m.tmdb_id is not None:
                row = self._conn.execute("SELECT * FROM movies WHERE tmdb_id = ?", (m.tmdb_id,)).fetchone()
            if row is None:
                row = self._conn.execute(
                    "SELECT * FROM movies WHERE title = ? COLLATE NOCASE AND year IS ? "
                    "AND media_type = ? AND (tmdb_id IS NULL OR tmdb_id IS ?)",
                    (m.title.strip(), m.year, m.media_type or "movie", m.tmdb_id),
                ).fetchone()
        return _row_to_movie(row) if row else None

    def search(self, query: str, limit: int = 10) -> list[Movie]:
        """Full-text search (FTS5), best BM25 match first. Title is weighted highest."""
        q = fts_query(query)
        if not q:
            return []
        with self._lock:
            try:
                rows = self._conn.execute(
                    "SELECT m.* FROM movies_fts JOIN movies m ON m.id = movies_fts.rowid "
                    "WHERE movies_fts MATCH ? ORDER BY bm25(movies_fts, 10.0, 1.0, 3.0, 2.0) LIMIT ?",
                    (q, limit),
                ).fetchall()
            except sqlite3.OperationalError:
                return []
        return [_row_to_movie(r) for r in rows]

    def browse(
        self,
        genres: Sequence[str] = (),
        match_all: bool = False,
        languages: Sequence[str] = (),
        year_min: int | None = None,
        year_max: int | None = None,
        media_type: str | None = None,
        sort: str = "popularity",
        limit: int = 24,
        offset: int = 0,
    ) -> tuple[list[Movie], int]:
        """Filter + sort the catalog. Returns (page of movies, total matching)."""
        where, params = [], []
        if genres:
            clauses = ["genres LIKE ?"] * len(genres)
            where.append("(" + (" AND " if match_all else " OR ").join(clauses) + ")")
            params += [f'%"{g}"%' for g in genres]
        if languages:
            where.append("language IN (" + ",".join("?" * len(languages)) + ")")
            params += list(languages)
        if media_type:
            where.append("media_type = ?")
            params.append(media_type)
        if year_min is not None:
            where.append("year >= ?")
            params.append(year_min)
        if year_max is not None:
            where.append("year <= ?")
            params.append(year_max)
        order = {
            "popularity": "popularity IS NULL, popularity DESC, title COLLATE NOCASE",
            "rating": "vote_average IS NULL, vote_average DESC, title COLLATE NOCASE",
            "newest": "year IS NULL, year DESC, title COLLATE NOCASE",
            "oldest": "year IS NULL, year ASC, title COLLATE NOCASE",
            "title": "title COLLATE NOCASE",
        }.get(sort, "title COLLATE NOCASE")
        if sort == "rating":  # a 9.0 from three votes shouldn't beat a 8.4 from thousands
            where.append("(vote_count IS NULL OR vote_count >= 100)")
        clause = ("WHERE " + " AND ".join(where)) if where else ""
        with self._lock:
            total = self._conn.execute(f"SELECT COUNT(*) FROM movies {clause}", params).fetchone()[0]
            rows = self._conn.execute(
                f"SELECT * FROM movies {clause} ORDER BY {order} LIMIT ? OFFSET ?", [*params, limit, offset]
            ).fetchall()
        return [_row_to_movie(r) for r in rows], total

    def count_by_type(self) -> dict[str, int]:
        with self._lock:
            rows = self._conn.execute("SELECT media_type, COUNT(*) FROM movies GROUP BY media_type").fetchall()
        return {r[0]: r[1] for r in rows}

    def genre_counts(self, media_type: str | None = None) -> dict[str, int]:
        counts: dict[str, int] = {}
        with self._lock:
            if media_type:
                rows = self._conn.execute(
                    "SELECT genres FROM movies WHERE media_type = ?", (media_type,)
                ).fetchall()
            else:
                rows = self._conn.execute("SELECT genres FROM movies").fetchall()
        for r in rows:
            for g in json.loads(r[0] or "[]"):
                counts[g] = counts.get(g, 0) + 1
        return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))

    def language_counts(self, media_type: str | None = None) -> dict[str, int]:
        extra, args = (" AND media_type = ?", (media_type,)) if media_type else ("", ())
        with self._lock:
            rows = self._conn.execute(
                f"SELECT language, COUNT(*) FROM movies WHERE language != ''{extra} GROUP BY language ORDER BY 2 DESC",
                args,
            ).fetchall()
        return {r[0]: r[1] for r in rows}

    # ----------------------------------------------------------------- writes
    def upsert(self, m: Movie) -> int:
        """Insert or update. Text changes invalidate the stored embedding."""
        params = _movie_to_params(m)
        existing = self.find_existing(m)
        with self._lock:
            if existing is None:
                cur = self._conn.execute(
                    "INSERT INTO movies (tmdb_id, title, year, overview, genres, keywords, cast_names, "
                    "director, collection_id, collection_name, vote_average, vote_count, popularity, "
                    "poster_path, language, media_type, seasons, episodes, source, needs_review, review_reason) "
                    "VALUES (:tmdb_id, :title, "
                    ":year, :overview, :genres, :keywords, :cast_names, :director, :collection_id, "
                    ":collection_name, :vote_average, :vote_count, :popularity, :poster_path, :language, "
                    ":media_type, :seasons, :episodes, :source, :needs_review, :review_reason)",
                    params,
                )
                self._conn.commit()
                return int(cur.lastrowid)

            old = self._conn.execute("SELECT * FROM movies WHERE id = ?", (existing.id,)).fetchone()
            params["id"] = existing.id
            # Never lose information we already have: a partial record must not blank these out.
            for field_name in ("tmdb_id", "vote_count", "seasons", "episodes"):
                if params[field_name] is None:
                    params[field_name] = old[field_name]
            if not params["language"]:
                params["language"] = old["language"]
            changed = any(old[f] != params[f] for f in _TEXT_FIELDS)
            self._conn.execute(
                "UPDATE movies SET tmdb_id=:tmdb_id, title=:title, year=:year, overview=:overview, "
                "genres=:genres, keywords=:keywords, cast_names=:cast_names, director=:director, "
                "collection_id=:collection_id, collection_name=:collection_name, "
                "vote_average=:vote_average, vote_count=:vote_count, popularity=:popularity, "
                "poster_path=:poster_path, language=:language, media_type=:media_type, "
                "seasons=:seasons, episodes=:episodes, source=:source, needs_review=:needs_review, review_reason=:review_reason "
                "WHERE id=:id",
                params,
            )
            if changed:
                self._conn.execute(
                    "UPDATE movies SET embedding=NULL, embedding_model=NULL WHERE id=?", (existing.id,)
                )
            self._conn.commit()
            return int(existing.id)

    def set_tmdb_id(self, movie_id: int, tmdb_id: int) -> bool:
        """Attach a TMDB id to an existing row. False if another row already owns that id."""
        with self._lock:
            try:
                self._conn.execute("UPDATE movies SET tmdb_id=? WHERE id=?", (tmdb_id, movie_id))
                self._conn.commit()
            except sqlite3.IntegrityError:
                self._conn.rollback()
                return False
        return True

    def fill_missing_language(self, title: str, year: int | None, language: str) -> int:
        with self._lock:
            cur = self._conn.execute(
                "UPDATE movies SET language=? WHERE source='seed' AND language='' "
                "AND title=? COLLATE NOCASE AND year IS ?",
                (language, title, year),
            )
            self._conn.commit()
        return cur.rowcount

    def tmdb_ids_missing_details(self) -> list[int]:
        """TMDB-sourced rows saved before language/vote_count were stored (for the refresh script)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT tmdb_id FROM movies WHERE tmdb_id IS NOT NULL AND (language = '' OR vote_count IS NULL) "
                "ORDER BY id"
            ).fetchall()
        return [r[0] for r in rows]

    def delete(self, movie_id: int) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM movies WHERE id = ?", (movie_id,))
            self._conn.commit()

    # -------------------------------------------------------------- embeddings
    def ids_needing_embedding(self, model: str) -> list[int]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id FROM movies WHERE embedding IS NULL OR embedding_model IS NOT ? ORDER BY id",
                (model,),
            ).fetchall()
        return [r[0] for r in rows]

    def set_embeddings(self, model: str, vectors: Mapping[int, np.ndarray]) -> None:
        with self._lock:
            self._conn.executemany(
                "UPDATE movies SET embedding=?, embedding_model=? WHERE id=?",
                [(np.asarray(v, dtype=np.float32).tobytes(), model, int(i)) for i, v in vectors.items()],
            )
            self._conn.commit()

    def load_embeddings(self, model: str) -> tuple[list[int], np.ndarray]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, embedding FROM movies WHERE embedding IS NOT NULL AND embedding_model = ? "
                "ORDER BY id",
                (model,),
            ).fetchall()
        if not rows:
            return [], np.zeros((0, 0), dtype=np.float32)
        ids = [r["id"] for r in rows]
        mat = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows])
        return ids, mat

    # ------------------------------------------------------------ data quality
    def flag(self, movie_id: int, reason: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE movies SET needs_review=1, review_reason=? WHERE id=?", (reason, movie_id)
            )
            self._conn.commit()

    def clear_flag(self, movie_id: int) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE movies SET needs_review=0, review_reason='' WHERE id=?", (movie_id,)
            )
            self._conn.commit()

    def review_queue(self) -> list[Movie]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM movies WHERE needs_review = 1 ORDER BY title COLLATE NOCASE"
            ).fetchall()
        return [_row_to_movie(r) for r in rows]

    def find_duplicates(self) -> list[list[Movie]]:
        """Groups of movies (or of series) with the same normalized title and years within 1 of each other."""
        groups: dict[tuple[str, str], list[Movie]] = {}
        for m in self.all_movies():
            groups.setdefault((normalize_title(m.title), m.media_type), []).append(m)
        out: list[list[Movie]] = []
        for items in groups.values():
            if len(items) < 2:
                continue
            close = [
                m
                for m in items
                if any(
                    o is not m and (m.year is None or o.year is None or abs(m.year - o.year) <= 1)
                    for o in items
                )
            ]
            if len(close) > 1:
                out.append(close)
        return out

    def known_tmdb_ids(self, tmdb_ids: Iterable[int]) -> set[int]:
        """Which of these TMDB ids are already stored? Makes bulk imports resumable."""
        ids = list(tmdb_ids)
        found: set[int] = set()
        with self._lock:
            for i in range(0, len(ids), 500):
                chunk = ids[i : i + 500]
                q = ",".join("?" * len(chunk))
                rows = self._conn.execute(f"SELECT tmdb_id FROM movies WHERE tmdb_id IN ({q})", chunk)
                found.update(r[0] for r in rows)
        return found

    def remove_seed_duplicates(self) -> int:
        """Delete starter-catalog rows that a TMDB import has duplicated under a slightly different id."""
        removed = 0
        for group in self.find_duplicates():
            if any(m.source == "tmdb" for m in group):
                for m in group:
                    if m.source == "seed":
                        self.delete(m.id)
                        removed += 1
        return removed

    def stats(self) -> dict:
        with self._lock:
            c = self._conn
            return {
                "total": c.execute("SELECT COUNT(*) FROM movies").fetchone()[0],
                "needs_review": c.execute("SELECT COUNT(*) FROM movies WHERE needs_review=1").fetchone()[0],
                "missing_poster": c.execute(
                    "SELECT COUNT(*) FROM movies WHERE poster_path IS NULL OR poster_path=''"
                ).fetchone()[0],
                "with_embedding": c.execute(
                    "SELECT COUNT(*) FROM movies WHERE embedding IS NOT NULL"
                ).fetchone()[0],
                "from_tmdb": c.execute("SELECT COUNT(*) FROM movies WHERE source='tmdb'").fetchone()[0],
                "series": c.execute("SELECT COUNT(*) FROM movies WHERE media_type='series'").fetchone()[0],
            }
