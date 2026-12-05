"""
Integration tests for civica.memory.checkpointer.

Exercises the real PostgresSaver against the test database. LangGraph's
setup() creates its own tables in the public schema, outside schema.sql, so
the db_schema fixture does not isolate them. These tests therefore use unique
per-test thread ids and delete every thread they create on teardown.
"""

import uuid
from collections.abc import Callable, Generator

import pytest
from langgraph.checkpoint.base import (
    CheckpointMetadata,
    empty_checkpoint,
)
from langgraph.checkpoint.postgres import PostgresSaver
from langchain_core.runnables import RunnableConfig

from civica.memory.checkpointer import get_saver

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_THREAD_ID_PREFIX = "test-thread-checkpointer"
_EMPTY_NAMESPACE = ""


def _config_for(thread_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": thread_id, "checkpoint_ns": _EMPTY_NAMESPACE}}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def saver() -> PostgresSaver:
    return get_saver()


@pytest.fixture()
def new_thread_id(saver: PostgresSaver) -> Generator[Callable[[], str], None, None]:
    """Makes a unique thread id per call, so parallel workers never share a thread."""
    created: list[str] = []

    def _make() -> str:
        thread_id = f"{_THREAD_ID_PREFIX}-{uuid.uuid4().hex}"
        created.append(thread_id)
        return thread_id

    try:
        yield _make
    finally:
        for thread_id in created:
            saver.delete_thread(thread_id)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_saved_checkpoint_can_be_restored(
    saver: PostgresSaver, new_thread_id: Callable[[], str]
) -> None:
    """A checkpoint written for a thread is readable back for that thread."""
    thread_id = new_thread_id()
    checkpoint = empty_checkpoint()

    saver.put(
        _config_for(thread_id),
        checkpoint,
        CheckpointMetadata(),
        {},
    )

    restored = saver.get_tuple(_config_for(thread_id))

    assert restored is not None
    assert restored.checkpoint["id"] == checkpoint["id"]


def test_unrelated_thread_returns_none(
    saver: PostgresSaver, new_thread_id: Callable[[], str]
) -> None:
    """A thread that was never written returns no checkpoint."""
    unrelated_thread_id = new_thread_id()
    saver.put(
        _config_for(new_thread_id()),
        empty_checkpoint(),
        CheckpointMetadata(),
        {},
    )

    restored = saver.get_tuple(_config_for(unrelated_thread_id))

    assert restored is None
