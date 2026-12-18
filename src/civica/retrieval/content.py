"""Semantic-search API for the official exam corpus."""

from collections.abc import Sequence
from typing import Protocol

import psycopg
import psycopg.rows
from pgvector.psycopg import register_vector
from pydantic import BaseModel, ConfigDict

from civica.db.session import run_on_connection
from civica.domain.chunk import Chunk
from civica.domain.source_ref import SourceRef
from civica.domain.themes import Theme
from civica.embeddings.embedder import DEFAULT_EMBEDDER, EMBEDDING_DIMENSIONS, Embedder

# The HNSW index is built on embedding::halfvec(EMBEDDING_DIMENSIONS).
# So the query side must cast through the same halfvec(N) to hit that index.
_SEARCH_SQL_TEMPLATE = """
SELECT
    text,
    theme,
    page_slug,
    section_id,
    chunk_index,
    content_hash,
    embedding::halfvec({dim}) <=> %s::halfvec({dim}) AS distance
FROM content_chunks
{where_clause}
ORDER BY distance ASC
LIMIT %s
"""

_THEME_CONDITION = "theme = %s"
# distance is repeated (not the `distance` alias) because Postgres cannot reference a
# SELECT alias in WHERE, and only this exact expression matches the HNSW index.
_FLOOR_CONDITION = "embedding::halfvec({dim}) <=> %s::halfvec({dim}) <= %s"


class ContentChunk(BaseModel):  # type: ignore[explicit-any]
    """A single corpus Chunk returned by search(), with its similarity to the query."""

    model_config = ConfigDict(frozen=True)

    chunk: Chunk
    similarity: float


# Passages read by section were never scored against a query, so they carry this placeholder, not a measured score.
_UNSCORED_SIMILARITY = 1.0


def as_unscored(chunks: Sequence[Chunk | ContentChunk]) -> list[ContentChunk]:
    """Wrap plain chunks as ContentChunks with a placeholder similarity; scored ones pass through."""
    return [
        c if isinstance(c, ContentChunk) else ContentChunk(chunk=c, similarity=_UNSCORED_SIMILARITY) for c in chunks
    ]


class SearchFn(Protocol):
    """Shape of `search` as callers consume it, so an injected retriever can be typed.

    The real `search` carries extra defaulted params; a test fake takes only these two.
    """

    def __call__(self, query: str, theme: Theme | None) -> list[ContentChunk]: ...


class _SearchRow(BaseModel):  # type: ignore[explicit-any]
    """One raw content_chunks row as returned by the search query.

    Columns map by name via psycopg class_row, so field access is typed rather
    than positional. `theme` is the stored slug string and `distance` is cosine
    distance, both DB-native; hydration into the domain shape (a Theme instance
    and similarity = 1 - distance) happens in to_content_chunk.
    """

    model_config = ConfigDict(frozen=True)

    text: str
    theme: str
    page_slug: str
    section_id: str
    chunk_index: int
    content_hash: str
    distance: float

    def to_content_chunk(self) -> ContentChunk:
        return ContentChunk(
            chunk=Chunk(
                theme=Theme.from_slug(self.theme),
                page_slug=self.page_slug,
                section_id=self.section_id,
                chunk_index=self.chunk_index,
                content_hash=self.content_hash,
                text=self.text,
            ),
            similarity=1 - self.distance,
        )

def _search_on_connection(
    query: str,
    theme: Theme | None,
    k: int,
    embedder: Embedder,
    conn: psycopg.Connection[psycopg.rows.TupleRow],
    min_similarity: float | None,
) -> list[ContentChunk]:
    register_vector(conn)
    query_vector = embedder.embed_query(query)

    conditions: list[str] = []
    params: list[object] = [query_vector]

    if theme is not None:
        conditions.append(_THEME_CONDITION)
        params.append(theme.slug)
    if min_similarity is not None:
        conditions.append(_FLOOR_CONDITION.format(dim=EMBEDDING_DIMENSIONS))
        params.append(query_vector)
        params.append(1 - min_similarity)

    where_clause = "WHERE " + " AND ".join(conditions) if conditions else ""
    sql = _SEARCH_SQL_TEMPLATE.format(dim=EMBEDDING_DIMENSIONS, where_clause=where_clause)
    params.append(k)

    with conn.cursor(row_factory=psycopg.rows.class_row(_SearchRow)) as cursor:
        cursor.execute(sql, params)
        rows = cursor.fetchall()

    return [row.to_content_chunk() for row in rows]

_READ_SECTIONS_SQL = """
SELECT text, theme, page_slug, section_id, chunk_index, content_hash
FROM content_chunks
WHERE (page_slug, section_id) IN (SELECT * FROM unnest(%s::text[], %s::text[]))
ORDER BY page_slug, section_id, chunk_index
"""


class SectionReader(Protocol):
    """Reads the chunks of the given sections, in order, grouped by section."""

    def __call__(self, sections: Sequence[SourceRef]) -> dict[SourceRef, list[Chunk]]: ...


class _ChunkRow(BaseModel):  # type: ignore[explicit-any]
    """One raw content_chunks row, without an embedding."""

    model_config = ConfigDict(frozen=True)

    text: str
    theme: str
    page_slug: str
    section_id: str
    chunk_index: int
    content_hash: str


def read_sections(
    sections: Sequence[SourceRef], conn: psycopg.Connection[psycopg.rows.TupleRow] | None = None
) -> dict[SourceRef, list[Chunk]]:
    """The chunks of each given section, by chunk_index; a section with no chunks is absent. No embedding call."""
    if not sections:
        return {}

    def read(connection: psycopg.Connection[psycopg.rows.TupleRow]) -> dict[SourceRef, list[Chunk]]:
        with connection.cursor(row_factory=psycopg.rows.class_row(_ChunkRow)) as cursor:
            cursor.execute(
                _READ_SECTIONS_SQL, ([s.page_slug for s in sections], [s.section_id for s in sections])
            )
            rows = cursor.fetchall()
        by_section: dict[SourceRef, list[Chunk]] = {}
        for row in rows:
            ref = SourceRef(page_slug=row.page_slug, section_id=row.section_id)
            by_section.setdefault(ref, []).append(
                Chunk(
                    theme=Theme.from_slug(row.theme), page_slug=row.page_slug, section_id=row.section_id,
                    chunk_index=row.chunk_index, content_hash=row.content_hash, text=row.text,
                )
            )
        return by_section

    return run_on_connection(read, conn)


def search(
    query: str,
    theme: Theme | None = None,
    k: int = 5,
    conn: psycopg.Connection[psycopg.rows.TupleRow] | None = None,
    *,
    embedder: Embedder = DEFAULT_EMBEDDER,
    min_similarity: float | None = None,
) -> list[ContentChunk]:
    """Semantic search over the official corpus, ranked by descending similarity.

    Embeds query using the given embedder (same one used for ingestion, by default).
    Ranks content_chunks rows by cosine similarity (1 - cosine distance) via the
    pgvector halfvec HNSW index.

    If theme is provided, results are hard-filtered (not a ranking preference)
    to that theme only. This inserts some deterministic behavior, reducing the
    probability of responses diverging from official study material.

    If min_similarity is provided, results below that similarity value are excluded.

    NB: If either of those filters is applied, less than k chunks may be returned.
    """
    return run_on_connection(
        lambda connection: _search_on_connection(
            query, theme, k, embedder, connection, min_similarity
        ),
        conn,
    )
