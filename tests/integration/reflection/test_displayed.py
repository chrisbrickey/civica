"""Integration tests for civica.reflection.displayed against a real, isolated Postgres schema."""

import uuid
from collections.abc import Callable

import psycopg
import psycopg.rows
import pytest

from civica.domain.source_ref import SourceRef
from civica.domain.themes import DROITS_ET_DEVOIRS, HISTOIRE_GEOGRAPHIE_ET_CULTURE, Theme
from civica.domain.user import UserId
from civica.embeddings.embedder import EMBEDDING_DIMENSIONS
from civica.ingestion.repository import EmbeddedChunk, upsert_chunks
from civica.reflection.displayed import (
    DisplayedRow,
    DisplayKind,
    DisplayReport,
    get_display_gaps,
    record_displayed,
)
from civica.retrieval.sections import OBJECTIVE_SECTION_IDS
from civica.users.service import register
from tests.support.users import TEST_BCRYPT_ROUNDS

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_USERNAME = "test-user"
_OTHER_USERNAME = "test-user-other"
_SECRET = "sample-secret"

_THEME = DROITS_ET_DEVOIRS
_OTHER_THEME = HISTOIRE_GEOGRAPHIE_ET_CULTURE
_VECTOR = [1.0] + [0.0] * (EMBEDDING_DIMENSIONS - 1)

_THREAD_ID = "sample-thread-001"
_TURN_ID = uuid.UUID("00000000-0000-0000-0000-0000000000b1")
_QUESTION_ID = "sample-question-id-001"

# Listed out of order across two pages, so the report's sorting is observable.
_SECTION_D = SourceRef(page_slug="sample-page-b", section_id="section-d")
_SECTION_A = SourceRef(page_slug="sample-page-a", section_id="section-a")
_SECTION_C = SourceRef(page_slug="sample-page-b", section_id="section-c")
_SECTION_B = SourceRef(page_slug="sample-page-a", section_id="section-b")
_THEME_SECTIONS = (_SECTION_D, _SECTION_A, _SECTION_C, _SECTION_B)
_SORTED_SECTIONS = [_SECTION_A, _SECTION_B, _SECTION_C, _SECTION_D]

_OBJECTIVE_SECTION = SourceRef(page_slug="sample-page-a", section_id=sorted(OBJECTIVE_SECTION_IDS)[0])
_OTHER_THEME_SECTION = SourceRef(page_slug="sample-page-other", section_id="section-other")

Conn = psycopg.Connection[psycopg.rows.TupleRow]


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


@pytest.fixture()
def user_id(db_schema: Conn) -> UserId:
    return register(_USERNAME, _SECRET, conn=db_schema, rounds=TEST_BCRYPT_ROUNDS)


@pytest.fixture()
def other_user_id(db_schema: Conn) -> UserId:
    return register(_OTHER_USERNAME, _SECRET, conn=db_schema, rounds=TEST_BCRYPT_ROUNDS)


@pytest.fixture()
def seeded_corpus(make_chunk_row: Callable[..., EmbeddedChunk], db_schema: Conn) -> None:
    """Four content sections on the theme, plus an objective section and another theme's section."""

    def chunk(theme: Theme, source: SourceRef) -> EmbeddedChunk:
        return make_chunk_row(
            theme=theme, embedding=_VECTOR, content_hash=f"hash-{source.page_slug}-{source.section_id}",
            page_slug=source.page_slug, section_id=source.section_id,
        )

    upsert_chunks(
        [
            *(chunk(_THEME, source) for source in _THEME_SECTIONS),
            chunk(_THEME, _OBJECTIVE_SECTION),
            chunk(_OTHER_THEME, _OTHER_THEME_SECTION),
        ],
        conn=db_schema,
    )


def _lesson_row(user_id: UserId, source: SourceRef) -> DisplayedRow:
    return DisplayedRow(
        user_id=user_id, thread_id=_THREAD_ID, turn_id=_TURN_ID,
        kind=DisplayKind.LESSON, question_id=None, source=source,
    )


def _question_row(user_id: UserId, source: SourceRef) -> DisplayedRow:
    return DisplayedRow(
        user_id=user_id, thread_id=_THREAD_ID, turn_id=_TURN_ID,
        kind=DisplayKind.QUESTION, question_id=_QUESTION_ID, source=source,
    )


def _report(user_id: UserId, conn: Conn) -> DisplayReport:
    return get_display_gaps(user_id, _THEME, conn=conn)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("seeded_corpus")
class TestDisplayGaps:
    """Displayed sections come from displayed_sources; gaps are the rest of the theme's sections."""

    def test_a_shown_lesson_and_an_unanswered_question_are_displayed_and_the_rest_are_gaps(
        self, db_schema: Conn, user_id: UserId
    ) -> None:
        record_displayed([_lesson_row(user_id, _SECTION_C), _question_row(user_id, _SECTION_A)], conn=db_schema)

        report = _report(user_id, db_schema)

        assert report.theme == _THEME
        assert report.displayed == [_SECTION_A, _SECTION_C]
        assert report.gaps == [_SECTION_B, _SECTION_D]
        assert report.displayed_fraction == pytest.approx(0.5)

    def test_a_learner_with_no_history_has_every_section_as_a_gap(
        self, db_schema: Conn, user_id: UserId
    ) -> None:
        report = _report(user_id, db_schema)

        assert report.displayed == []
        assert report.gaps == _SORTED_SECTIONS
        assert report.displayed_fraction == 0.0

    def test_displayed_sections_are_per_learner(
        self, db_schema: Conn, user_id: UserId, other_user_id: UserId
    ) -> None:
        record_displayed([_lesson_row(other_user_id, _SECTION_B)], conn=db_schema)

        report = _report(user_id, db_schema)

        assert report.displayed == []
        assert _SECTION_B in report.gaps

    def test_a_section_shown_several_times_counts_once(self, db_schema: Conn, user_id: UserId) -> None:
        record_displayed(
            [_lesson_row(user_id, _SECTION_B), _question_row(user_id, _SECTION_B)], conn=db_schema
        )
        record_displayed([_question_row(user_id, _SECTION_B)], conn=db_schema)

        report = _report(user_id, db_schema)

        assert report.displayed == [_SECTION_B]
        assert report.displayed_fraction == pytest.approx(0.25)

    def test_sections_outside_the_theme_are_not_counted(self, db_schema: Conn, user_id: UserId) -> None:
        record_displayed(
            [_lesson_row(user_id, _OBJECTIVE_SECTION), _question_row(user_id, _OTHER_THEME_SECTION)],
            conn=db_schema,
        )

        report = _report(user_id, db_schema)

        assert report.displayed == []
        assert report.gaps == _SORTED_SECTIONS
        assert report.displayed_fraction == 0.0


def test_a_theme_with_no_sections_reports_nothing_displayed(db_schema: Conn, user_id: UserId) -> None:
    report = _report(user_id, db_schema)

    assert report.displayed == []
    assert report.gaps == []
    assert report.displayed_fraction == 0.0


def test_recording_no_rows_writes_nothing(db_schema: Conn, user_id: UserId) -> None:
    record_displayed([], conn=db_schema)

    row = db_schema.execute("SELECT COUNT(*) FROM displayed_sources").fetchone()
    assert row is not None
    assert row[0] == 0
