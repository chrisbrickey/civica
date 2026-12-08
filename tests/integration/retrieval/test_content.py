"""
Integration tests for civica.retrieval.content.

Query embeddings are injected (no network calls, not 'external').

Corpus embeddings are fixed, hand-picked fake vectors (not real OpenAI output)
chosen so their cosine similarity to the stubbed query vector is hand-computable.

Exercises search() against a real (isolated, per-test) Postgres schema.
"""

from collections.abc import Callable

import psycopg
import psycopg.rows
import pytest

from civica.domain.chunk import Chunk
from civica.domain.source_ref import SourceRef
from civica.domain.themes import DROITS_ET_DEVOIRS, HISTOIRE_GEOGRAPHIE_ET_CULTURE, Theme
from civica.embeddings.embedder import EMBEDDING_DIMENSIONS, Embedder
from civica.ingestion.repository import EmbeddedChunk, upsert_chunks
from civica.retrieval import content

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_THEME_A = DROITS_ET_DEVOIRS
_THEME_B = HISTOIRE_GEOGRAPHIE_ET_CULTURE

_DEFAULT_QUERY_TEXT = "sample-query"

_SIMILARITY_TOLERANCE = 1e-2  # HNSW index compares half-precision halfvec casts
_FLOOR_BELOW_PARTIAL_MATCH = 0.5  # above orthogonal (0.0), below partial match (~0.707)
_FLOOR_ABOVE_PARTIAL_MATCH = 0.9  # above partial match (~0.707), below exact match (1.0)

# The stubbed query embedding lives on axis 0; embeddings built on that axis
# match the query exactly, embeddings on any other axis are orthogonal to it.
_QUERY_AXIS = 0
_ORTHOGONAL_AXIS = 1

_FAKE_MODEL = "test-embedding-model"


# ---------------------------------------------------------------------------
# Vector helpers
# ---------------------------------------------------------------------------


def _unit_vector(axis: int) -> list[float]:
    """A unit vector at EMBEDDING_DIMENSIONS with a single 1.0 at `axis`."""
    vector = [0.0] * EMBEDDING_DIMENSIONS
    vector[axis] = 1.0
    return vector


def _combine_vectors(*vectors: list[float]) -> list[float]:
    """Component-wise sum of same-length vectors, left unnormalized."""
    return [sum(components) for components in zip(*vectors)]


def _matching_embedding() -> list[float]:
    """An embedding identical to the stubbed query vector (cosine similarity 1.0)."""
    return _unit_vector(_QUERY_AXIS)


def _orthogonal_embedding() -> list[float]:
    """An embedding orthogonal to the stubbed query vector (cosine similarity 0.0)."""
    return _unit_vector(_ORTHOGONAL_AXIS)


def _fake_embedder(vector: list[float]) -> Embedder:
    """Build a fake Embedder whose embed_query returns a fixed vector for any text.

    Passed through search()'s embedder injection so no network calls. search()
    never batch-embeds, so `embed` raises if it is ever called.
    """

    def _unreachable_embed(texts: list[str]) -> list[list[float]]:
        raise AssertionError("search() must not batch-embed")

    return Embedder(model=_FAKE_MODEL, embed=_unreachable_embed, embed_query=lambda text: vector)


_DEFAULT_QUERY_VECTOR = _unit_vector(_QUERY_AXIS)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def seed(
    db_schema: psycopg.Connection[psycopg.rows.TupleRow],
) -> Callable[[list[EmbeddedChunk]], None]:
    """Upsert chunk rows on the per-test schema connection."""

    def _seed(rows: list[EmbeddedChunk]) -> None:
        upsert_chunks(rows, conn=db_schema)

    return _seed


@pytest.fixture()
def run_search(
    db_schema: psycopg.Connection[psycopg.rows.TupleRow],
) -> Callable[..., list[content.ContentChunk]]:
    """Run content.search with the default query text on the per-test schema.

    Injects a fake embedder (defaulting to the stubbed query vector) so no
    test can hit the embeddings API; pass query_vector to exercise a different one.
    """

    def _run(
        theme: Theme | None = None,
        k: int = 5,
        query_vector: list[float] = _DEFAULT_QUERY_VECTOR,
        min_similarity: float | None = None,
    ) -> list[content.ContentChunk]:
        return content.search(
            query=_DEFAULT_QUERY_TEXT,
            theme=theme,
            k=k,
            conn=db_schema,
            embedder=_fake_embedder(query_vector),
            min_similarity=min_similarity,
        )

    return _run


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestOrderingBySimilarity:
    """search() returns seeded chunks ordered by descending similarity."""

    def test_returns_chunks_ordered_by_descending_similarity(
        self,
        make_chunk_row: Callable[..., EmbeddedChunk],
        seed: Callable[[list[EmbeddedChunk]], None],
        run_search: Callable[..., list[content.ContentChunk]],
    ) -> None:
        # cosine similarity to the stubbed query vector:
        #   exact_match:      identical vector            -> 1.0
        #   partial_match:    query + orthogonal, unnormalized -> 1/sqrt(2) ~= 0.707
        #   orthogonal_match: no overlap with the query   -> 0.0
        exact_match = make_chunk_row(
            theme=_THEME_A, embedding=_matching_embedding(), content_hash="hash-exact"
        )
        partial_match = make_chunk_row(
            theme=_THEME_A,
            embedding=_combine_vectors(_matching_embedding(), _orthogonal_embedding()),
            content_hash="hash-partial",
        )
        orthogonal_match = make_chunk_row(
            theme=_THEME_A,
            embedding=_orthogonal_embedding(),
            content_hash="hash-orthogonal",
        )
        seed([orthogonal_match, exact_match, partial_match])

        results = run_search(k=3)

        assert [result.chunk.content_hash for result in results] == [
            exact_match.chunk.content_hash,
            partial_match.chunk.content_hash,
            orthogonal_match.chunk.content_hash,
        ]
        assert results[0].similarity > results[1].similarity > results[2].similarity


class TestThemeFilter:
    """The theme filter is a hard filter, not just an ordering preference."""

    def test_theme_filter_excludes_more_similar_chunk_from_other_theme(
        self,
        make_chunk_row: Callable[..., EmbeddedChunk],
        seed: Callable[[list[EmbeddedChunk]], None],
        run_search: Callable[..., list[content.ContentChunk]],
    ) -> None:
        # The theme-A chunk is the closer match to the query, but the filter
        # requests theme B, so only the (less similar) theme-B chunk returns.
        more_similar_other_theme = make_chunk_row(
            theme=_THEME_A, embedding=_matching_embedding(), content_hash="hash-theme-a"
        )
        less_similar_target_theme = make_chunk_row(
            theme=_THEME_B,
            embedding=_orthogonal_embedding(),
            content_hash="hash-theme-b",
        )
        seed([more_similar_other_theme, less_similar_target_theme])

        results = run_search(theme=_THEME_B)

        assert [result.chunk.content_hash for result in results] == [
            less_similar_target_theme.chunk.content_hash
        ]
        assert all(result.chunk.theme == _THEME_B for result in results)


class TestSimilarityComputation:
    """similarity equals 1 - cosine_distance, verified with hand-computable vectors."""

    def test_orthogonal_vectors_have_zero_similarity(
        self,
        make_chunk_row: Callable[..., EmbeddedChunk],
        seed: Callable[[list[EmbeddedChunk]], None],
        run_search: Callable[..., list[content.ContentChunk]],
    ) -> None:
        chunk = make_chunk_row(
            theme=_THEME_A,
            embedding=_orthogonal_embedding(),
            content_hash="hash-orthogonal",
        )
        seed([chunk])

        results = run_search(k=1)

        assert results[0].similarity == pytest.approx(0.0, abs=_SIMILARITY_TOLERANCE)

    def test_identical_vectors_have_full_similarity(
        self,
        make_chunk_row: Callable[..., EmbeddedChunk],
        seed: Callable[[list[EmbeddedChunk]], None],
        run_search: Callable[..., list[content.ContentChunk]],
    ) -> None:
        chunk = make_chunk_row(
            theme=_THEME_A,
            embedding=_matching_embedding(),
            content_hash="hash-identical",
        )
        seed([chunk])

        results = run_search(k=1)

        assert results[0].similarity == pytest.approx(1.0, abs=_SIMILARITY_TOLERANCE)


class TestResultLimit:
    """k caps the number of rows returned."""

    def test_k_limits_number_of_results(
        self,
        make_chunk_row: Callable[..., EmbeddedChunk],
        seed: Callable[[list[EmbeddedChunk]], None],
        run_search: Callable[..., list[content.ContentChunk]],
    ) -> None:
        rows = [
            make_chunk_row(
                theme=_THEME_A,
                embedding=_unit_vector(axis),
                content_hash=f"hash-{axis}",
            )
            for axis in range(4)
        ]
        seed(rows)

        results = run_search(k=2)

        assert len(results) == 2


class TestFieldRoundTrip:
    """Returned ContentChunk fields round-trip what was seeded."""

    def test_fields_round_trip_seeded_values(
        self,
        make_chunk_row: Callable[..., EmbeddedChunk],
        seed: Callable[[list[EmbeddedChunk]], None],
        run_search: Callable[..., list[content.ContentChunk]],
    ) -> None:
        seeded = make_chunk_row(
            theme=_THEME_A,
            embedding=_matching_embedding(),
            content_hash="hash-round-trip",
            text="sample-text-round-trip",
            page_slug="sample-page-round-trip",
            section_id="section-round-trip",
            chunk_index=7,
        )
        seed([seeded])

        results = run_search(k=1)

        assert len(results) == 1
        result = results[0]
        assert result.chunk.text == seeded.chunk.text
        assert isinstance(result.chunk.theme, Theme)
        assert result.chunk.theme.slug == seeded.chunk.theme.slug
        assert result.chunk.page_slug == seeded.chunk.page_slug
        assert result.chunk.section_id == seeded.chunk.section_id
        assert result.chunk.chunk_index == seeded.chunk.chunk_index
        assert result.chunk.content_hash == seeded.chunk.content_hash


class TestMinSimilarityFloor:
    """min_similarity is an optional hard floor.

    If set, chunks with similarity below the minimum are dropped.
    If not set, those chunks should be returned."""

    def test_omitting_min_similarity_returns_below_floor_chunks(
        self,
        make_chunk_row: Callable[..., EmbeddedChunk],
        seed: Callable[[list[EmbeddedChunk]], None],
        run_search: Callable[..., list[content.ContentChunk]],
    ) -> None:
        orthogonal_match = make_chunk_row(
            theme=_THEME_A, embedding=_orthogonal_embedding(), content_hash="hash-orthogonal"
        )
        seed([orthogonal_match])

        results = run_search()

        assert [result.chunk.content_hash for result in results] == [
            orthogonal_match.chunk.content_hash
        ]

    def test_floor_excludes_orthogonal_and_keeps_matching(
        self,
        make_chunk_row: Callable[..., EmbeddedChunk],
        seed: Callable[[list[EmbeddedChunk]], None],
        run_search: Callable[..., list[content.ContentChunk]],
    ) -> None:
        orthogonal_match = make_chunk_row(
            theme=_THEME_A, embedding=_orthogonal_embedding(), content_hash="hash-orthogonal"
        )
        exact_match = make_chunk_row(
            theme=_THEME_A, embedding=_matching_embedding(), content_hash="hash-exact"
        )
        seed([orthogonal_match, exact_match])

        results = run_search(min_similarity=_FLOOR_BELOW_PARTIAL_MATCH)

        assert [result.chunk.content_hash for result in results] == [
            exact_match.chunk.content_hash
        ]

    def test_partial_match_kept_when_floor_is_below_it(
        self,
        make_chunk_row: Callable[..., EmbeddedChunk],
        seed: Callable[[list[EmbeddedChunk]], None],
        run_search: Callable[..., list[content.ContentChunk]],
    ) -> None:
        partial_match = make_chunk_row(
            theme=_THEME_A,
            embedding=_combine_vectors(_matching_embedding(), _orthogonal_embedding()),
            content_hash="hash-partial",
        )
        seed([partial_match])

        results = run_search(min_similarity=_FLOOR_BELOW_PARTIAL_MATCH)

        assert [result.chunk.content_hash for result in results] == [
            partial_match.chunk.content_hash
        ]

    def test_partial_match_excluded_when_floor_is_above_it(
        self,
        make_chunk_row: Callable[..., EmbeddedChunk],
        seed: Callable[[list[EmbeddedChunk]], None],
        run_search: Callable[..., list[content.ContentChunk]],
    ) -> None:
        partial_match = make_chunk_row(
            theme=_THEME_A,
            embedding=_combine_vectors(_matching_embedding(), _orthogonal_embedding()),
            content_hash="hash-partial",
        )
        seed([partial_match])

        results = run_search(min_similarity=_FLOOR_ABOVE_PARTIAL_MATCH)

        assert results == []

    def test_floor_and_theme_filter_compose(
        self,
        make_chunk_row: Callable[..., EmbeddedChunk],
        seed: Callable[[list[EmbeddedChunk]], None],
        run_search: Callable[..., list[content.ContentChunk]],
    ) -> None:
        # High-similarity but wrong theme, and right theme but below the floor: both excluded.
        high_similarity_wrong_theme = make_chunk_row(
            theme=_THEME_A, embedding=_matching_embedding(), content_hash="hash-wrong-theme"
        )
        low_similarity_right_theme = make_chunk_row(
            theme=_THEME_B, embedding=_orthogonal_embedding(), content_hash="hash-below-floor"
        )
        seed([high_similarity_wrong_theme, low_similarity_right_theme])

        results = run_search(theme=_THEME_B, min_similarity=_FLOOR_BELOW_PARTIAL_MATCH)

        assert results == []

    def test_no_chunk_clearing_floor_returns_empty_list(
        self,
        make_chunk_row: Callable[..., EmbeddedChunk],
        seed: Callable[[list[EmbeddedChunk]], None],
        run_search: Callable[..., list[content.ContentChunk]],
    ) -> None:
        orthogonal_match = make_chunk_row(
            theme=_THEME_A, embedding=_orthogonal_embedding(), content_hash="hash-orthogonal"
        )
        partial_match = make_chunk_row(
            theme=_THEME_A,
            embedding=_combine_vectors(_matching_embedding(), _orthogonal_embedding()),
            content_hash="hash-partial",
        )
        seed([orthogonal_match, partial_match])

        results = run_search(min_similarity=_FLOOR_ABOVE_PARTIAL_MATCH)

        assert results == []


# ---------------------------------------------------------------------------
# read_sections: chunks read by section, with no query and no embedding
# ---------------------------------------------------------------------------

_PAGE_1 = "sample-page-001"
_PAGE_2 = "sample-page-002"
_SECTION_1 = "section-001"
_SECTION_2 = "section-002"
_READ_A = SourceRef(page_slug=_PAGE_1, section_id=_SECTION_1)
_READ_B = SourceRef(page_slug=_PAGE_1, section_id=_SECTION_2)
# Same section id as _READ_A on another page: a different section.
_SAME_ID_OTHER_PAGE = SourceRef(page_slug=_PAGE_2, section_id=_SECTION_1)
_UNSEEDED = SourceRef(page_slug=_PAGE_2, section_id=_SECTION_2)
# Seeded out of order, so ordering by chunk_index is observable.
_READ_A_CHUNK_INDEXES = (2, 0, 1)


class TestReadSections:
    """read_sections returns only the given (page_slug, section_id) pairs' chunks, grouped by section."""

    @pytest.fixture()
    def seeded_sections(
        self,
        make_chunk_row: Callable[..., EmbeddedChunk],
        seed: Callable[[list[EmbeddedChunk]], None],
    ) -> None:
        def row(source: SourceRef, chunk_index: int, theme: Theme = _THEME_A) -> EmbeddedChunk:
            label = f"{source.page_slug}-{source.section_id}-{chunk_index}"
            return make_chunk_row(
                theme=theme, embedding=_matching_embedding(), content_hash=f"hash-{label}",
                text=f"sample-text-{label}", page_slug=source.page_slug,
                section_id=source.section_id, chunk_index=chunk_index,
            )

        seed([
            *(row(_READ_A, index) for index in _READ_A_CHUNK_INDEXES),
            row(_READ_B, 0, _THEME_B),
            row(_SAME_ID_OTHER_PAGE, 0),
        ])

    @pytest.mark.usefixtures("seeded_sections")
    def test_returns_only_the_requested_sections_chunks_grouped_by_section(
        self, db_schema: psycopg.Connection[psycopg.rows.TupleRow]
    ) -> None:
        read = content.read_sections([_READ_A, _READ_B], conn=db_schema)

        assert set(read) == {_READ_A, _READ_B}
        for source, chunks in read.items():
            assert chunks
            assert all(isinstance(chunk, Chunk) for chunk in chunks)
            assert {SourceRef(page_slug=c.page_slug, section_id=c.section_id) for c in chunks} == {source}

    @pytest.mark.usefixtures("seeded_sections")
    def test_a_sections_chunks_are_ordered_by_chunk_index(
        self, db_schema: psycopg.Connection[psycopg.rows.TupleRow]
    ) -> None:
        read = content.read_sections([_READ_A], conn=db_schema)

        assert [chunk.chunk_index for chunk in read[_READ_A]] == sorted(_READ_A_CHUNK_INDEXES)

    @pytest.mark.usefixtures("seeded_sections")
    def test_a_section_with_no_chunks_is_absent(
        self, db_schema: psycopg.Connection[psycopg.rows.TupleRow]
    ) -> None:
        read = content.read_sections([_READ_A, _UNSEEDED], conn=db_schema)

        assert set(read) == {_READ_A}

    def test_no_sections_read_nothing(self, db_schema: psycopg.Connection[psycopg.rows.TupleRow]) -> None:
        assert content.read_sections([], conn=db_schema) == {}
