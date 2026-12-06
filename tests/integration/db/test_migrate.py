"""
Tests for civica.db.migrate public API.

These tests run against the local test database (civica_test via docker-compose).
They are NOT marked @pytest.mark.external because local docker Postgres is a normal
test dependency, not a remote service.
"""

import psycopg
import psycopg.rows
import pytest

from civica.db.migrate import apply_schema
from civica.db.pool import get_pool


def test_apply_schema_enables_vector_extension() -> None:
    """apply_schema() results in the vector extension being present in pg_extension.
    apply_schema() should enable the pgvector extension."""
    apply_schema()
    pool = get_pool()
    with pool.connection() as conn:
        result = conn.execute(
            "SELECT extname FROM pg_extension WHERE extname = 'vector'"
        ).fetchone()
    assert result is not None
    assert result["extname"] == "vector"


def test_apply_schema_is_idempotent() -> None:
    """Calling apply_schema() twice does not raise.
    apply_schema() is idempotent so calling it twice should not raise."""
    apply_schema()
    apply_schema()


_PLANNER_TELEMETRY_TABLES = ("planner_trace", "retrieval_gaps")


@pytest.mark.parametrize("table", _PLANNER_TELEMETRY_TABLES)
def test_apply_schema_creates_planner_telemetry_tables(
    db_schema: psycopg.Connection[psycopg.rows.TupleRow], table: str
) -> None:
    """The planner trace and retrieval gap tables exist after migration, and survive a re-run."""
    apply_schema(conn=db_schema)

    row = db_schema.execute("SELECT to_regclass(%s)", (table,)).fetchone()
    assert row is not None
    assert row[0] is not None


_DISPLAYED_TABLE = "displayed_sources"
_DISPLAYED_INDEX_COLUMNS = "(user_id, page_slug, section_id)"


def test_apply_schema_creates_displayed_sources_with_its_lookup_index(
    db_schema: psycopg.Connection[psycopg.rows.TupleRow],
) -> None:
    """displayed_sources exists after migration, with a per-learner section index, and survives a re-run."""
    apply_schema(conn=db_schema)

    # Qualified by the test's own schema, so a table left in public cannot satisfy it.
    table = db_schema.execute(
        "SELECT to_regclass(current_schema() || '.' || %s)", (_DISPLAYED_TABLE,)
    ).fetchone()
    assert table is not None
    assert table[0] is not None
    indexes = db_schema.execute(
        "SELECT indexdef FROM pg_indexes WHERE schemaname = current_schema() AND tablename = %s",
        (_DISPLAYED_TABLE,),
    ).fetchall()
    assert any(_DISPLAYED_INDEX_COLUMNS in row[0] for row in indexes), indexes
