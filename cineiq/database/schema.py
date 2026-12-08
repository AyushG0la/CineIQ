"""SQLite schema. FTS5 is an external-content index kept in sync by triggers."""
from __future__ import annotations

import sqlite3

SCHEMA = """
CREATE TABLE IF NOT EXISTS movies (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    tmdb_id         INTEGER UNIQUE,
    title           TEXT NOT NULL,
    year            INTEGER,
    overview        TEXT NOT NULL DEFAULT '',
    genres          TEXT NOT NULL DEFAULT '[]',
    keywords        TEXT NOT NULL DEFAULT '[]',
    cast_names      TEXT NOT NULL DEFAULT '[]',
    director        TEXT NOT NULL DEFAULT '',
    collection_id   INTEGER,
    collection_name TEXT,
    vote_average    REAL,
    vote_count      INTEGER,
    popularity      REAL,
    poster_path     TEXT,
    language        TEXT NOT NULL DEFAULT '',
    source          TEXT NOT NULL DEFAULT 'seed',
    needs_review    INTEGER NOT NULL DEFAULT 0,
    review_reason   TEXT NOT NULL DEFAULT '',
    embedding       BLOB,
    embedding_model TEXT
);

CREATE INDEX IF NOT EXISTS idx_movies_title_year ON movies (title COLLATE NOCASE, year);
CREATE INDEX IF NOT EXISTS idx_movies_review ON movies (needs_review);

CREATE VIRTUAL TABLE IF NOT EXISTS movies_fts USING fts5(
    title, overview, director, cast_names,
    content='movies', content_rowid='id',
    tokenize='unicode61 remove_diacritics 2'
);

CREATE TRIGGER IF NOT EXISTS movies_ai AFTER INSERT ON movies BEGIN
    INSERT INTO movies_fts (rowid, title, overview, director, cast_names)
    VALUES (new.id, new.title, new.overview, new.director, new.cast_names);
END;

CREATE TRIGGER IF NOT EXISTS movies_ad AFTER DELETE ON movies BEGIN
    INSERT INTO movies_fts (movies_fts, rowid, title, overview, director, cast_names)
    VALUES ('delete', old.id, old.title, old.overview, old.director, old.cast_names);
END;

CREATE TRIGGER IF NOT EXISTS movies_au AFTER UPDATE OF title, overview, director, cast_names ON movies BEGIN
    INSERT INTO movies_fts (movies_fts, rowid, title, overview, director, cast_names)
    VALUES ('delete', old.id, old.title, old.overview, old.director, old.cast_names);
    INSERT INTO movies_fts (rowid, title, overview, director, cast_names)
    VALUES (new.id, new.title, new.overview, new.director, new.cast_names);
END;
"""

# Columns added after version 1. Databases created by an older version get them via ALTER TABLE.
MIGRATIONS = {
    "vote_count": "ALTER TABLE movies ADD COLUMN vote_count INTEGER",
    "language": "ALTER TABLE movies ADD COLUMN language TEXT NOT NULL DEFAULT ''",
}


def init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    existing = {row[1] for row in conn.execute("PRAGMA table_info(movies)")}
    for column, ddl in MIGRATIONS.items():
        if column not in existing:
            conn.execute(ddl)
    conn.commit()
