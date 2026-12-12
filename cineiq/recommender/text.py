from __future__ import annotations

from ..database.models import Movie


def movie_text(m: Movie) -> str:
    """The text that gets embedded. Title + genres + plot + keywords + people."""
    parts = [f"{m.title} ({m.year})." if m.year else f"{m.title}."]
    if m.is_series:
        parts.append("TV series.")
    if m.genres:
        parts.append("Genres: " + ", ".join(m.genres) + ".")
    if m.overview:
        parts.append(m.overview)
    if m.keywords:
        parts.append("Themes: " + ", ".join(m.keywords) + ".")
    if m.director:
        parts.append(f"{'Created' if m.is_series else 'Directed'} by {m.director}.")
    if m.cast:
        parts.append("Starring " + ", ".join(m.cast[:4]) + ".")
    return " ".join(parts)
