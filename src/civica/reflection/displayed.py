"""What the learner has been shown, and which sections of a theme they have not."""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol

import psycopg
import psycopg.rows
from pydantic import BaseModel, ConfigDict

from civica.db.session import run_on_connection
from civica.domain.source_ref import SourceRef
from civica.domain.themes import Theme
from civica.domain.user import UserId
from civica.retrieval.sections import theme_sections

_INSERT_SQL = """
INSERT INTO displayed_sources (user_id, thread_id, turn_id, kind, question_id, page_slug, section_id)
VALUES (%s, %s, %s, %s, %s, %s, %s)
"""

_DISPLAYED_SQL = "SELECT DISTINCT page_slug, section_id FROM displayed_sources WHERE user_id = %s"

Conn = psycopg.Connection[psycopg.rows.TupleRow]


class DisplayKind(StrEnum):
    LESSON = "lesson"
    QUESTION = "question"


@dataclass(frozen=True)
class DisplayedRow:
    """One section shown to a learner, by a lesson or by a question."""

    user_id: UserId
    thread_id: str
    turn_id: uuid.UUID
    kind: DisplayKind
    question_id: str | None
    source: SourceRef


class DisplayReport(BaseModel):  # type: ignore[explicit-any]
    """A theme's sections split into those the learner has been shown and those they have not."""

    model_config = ConfigDict(frozen=True)

    theme: Theme
    displayed: list[SourceRef]
    gaps: list[SourceRef]
    displayed_fraction: float


class DisplayGaps(Protocol):
    """Reads a learner's display report for a theme."""

    def __call__(self, user_id: UserId, theme: Theme) -> DisplayReport: ...


class DisplayedWriter(Protocol):
    """Appends displayed rows to the operator log."""

    def record(self, rows: Sequence[DisplayedRow]) -> None: ...


def _sort_key(source: SourceRef) -> tuple[str, str]:
    return (source.page_slug, source.section_id)


def _gaps_on_connection(user_id: UserId, theme: Theme, conn: Conn) -> DisplayReport:
    universe = theme_sections(theme, conn)
    with conn.cursor(row_factory=psycopg.rows.class_row(SourceRef)) as cursor:
        cursor.execute(_DISPLAYED_SQL, (user_id,))
        shown = set(cursor.fetchall())
    displayed = sorted((s for s in universe if s in shown), key=_sort_key)
    gaps = sorted((s for s in universe if s not in shown), key=_sort_key)
    fraction = len(displayed) / len(universe) if universe else 0.0
    return DisplayReport(theme=theme, displayed=displayed, gaps=gaps, displayed_fraction=fraction)


def get_display_gaps(user_id: UserId, theme: Theme, conn: Conn | None = None) -> DisplayReport:
    """The theme's sections the learner has and has not been shown; deterministic, no LLM."""
    return run_on_connection(lambda connection: _gaps_on_connection(user_id, theme, connection), conn)


def record_displayed(rows: Sequence[DisplayedRow], conn: Conn | None = None) -> None:
    """Append one displayed_sources row per section shown."""
    if not rows:
        return
    params = [
        (r.user_id, r.thread_id, r.turn_id, r.kind.value, r.question_id, r.source.page_slug, r.source.section_id)
        for r in rows
    ]

    def insert(connection: Conn) -> None:
        with connection.cursor() as cursor:
            cursor.executemany(_INSERT_SQL, params)

    run_on_connection(insert, conn)


class PostgresDisplayedWriter:
    """DisplayedWriter backed by the displayed_sources table."""

    def record(self, rows: Sequence[DisplayedRow]) -> None:
        record_displayed(rows)
