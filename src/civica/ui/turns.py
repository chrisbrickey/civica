"""Server-owned coach turns. Each run in its own worker thread."""

import logging
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import StreamMode

from civica.domain.user import UserId
from civica.graph.fixed_path import QUIZ_ME_OPEN, TEACH_ME_OPEN
from civica.graph.graph import SCORE_ANSWER, GraphInput, GraphState
from civica.graph.nodes import START_TURN, PlannerContext
from civica.llm.usage import UsageTally

logger = logging.getLogger(__name__)

CoachGraph = CompiledStateGraph[GraphState, PlannerContext, GraphInput, GraphState]

_UNKNOWN: Final = "unknown"
_NO_HALT_REASON: Final = "none"
_STREAM_MODES: Final[list[StreamMode]] = ["updates"]
# The nodes that open a turn and set its id: one per input kind.
_TURN_OPENERS: Final = frozenset({START_TURN, SCORE_ANSWER, TEACH_ME_OPEN, QUIZ_ME_OPEN})


def coach_config(user_id: UserId) -> RunnableConfig:
    """The config of the user's one coach conversation, which PostgresSaver restores."""
    return {"configurable": {"thread_id": f"{user_id}:coach"}}


class TurnStatus(StrEnum):
    RUNNING = "running"
    FINISHED = "finished"
    FAILED = "failed"


class TurnAlreadyRunning(Exception):
    """The user already has a live turn."""


@dataclass(frozen=True)
class TurnSnapshot:
    """A frozen view of a turn's progress."""

    status: TurnStatus
    error_type: str | None
    turn_id: str | None
    halt_reason: str | None


class ActiveTurn:
    """Thread-safe progress of one turn. The worker writes it and pages read it."""

    def __init__(self, learner_message: str) -> None:
        self.learner_message = learner_message
        self._lock = threading.Lock()
        self._ended = threading.Event()
        self._status = TurnStatus.RUNNING
        self._error_type: str | None = None
        self._turn_id: str | None = None
        self._halt_reason: str | None = None

    def snapshot(self) -> TurnSnapshot:
        with self._lock:
            return TurnSnapshot(self._status, self._error_type, self._turn_id, self._halt_reason)

    def wait(self, timeout: float) -> bool:
        """Block until the turn ends. False if it is still running at the timeout."""
        return self._ended.wait(timeout)

    def apply(self, node: str, values: Mapping[str, object] | Sequence[Mapping[str, object]] | None) -> None:
        """Fold one node update into the turn's progress."""
        if values is None:
            return
        # A node that wrote several updates in one step, such as parallel tool calls, reports them as a list.
        updates = [values] if isinstance(values, Mapping) else values
        with self._lock:
            for update in updates:
                if node in _TURN_OPENERS:
                    self._turn_id = str(update["turn_id"])
                if update.get("halt_reason") is not None:
                    self._halt_reason = str(update["halt_reason"])

    def end(self, status: TurnStatus, error_type: str | None = None) -> None:
        with self._lock:
            self._status = status
            self._error_type = error_type
        self._ended.set()


class TurnRunner:
    """Starts turns on worker threads and tracks the live one of each user."""

    def __init__(self, graph: CoachGraph) -> None:
        self._graph = graph
        self._lock = threading.Lock()
        self._live: dict[UserId, ActiveTurn] = {}

    def start(self, user_id: UserId, graph_input: GraphInput) -> ActiveTurn:
        """Run a turn in the background. Raises TurnAlreadyRunning if the user has a live one."""
        with self._lock:
            if user_id in self._live:
                raise TurnAlreadyRunning(f"User {user_id} already has a turn running")
            turn = ActiveTurn(graph_input.get("learner_message") or self._saved_message(user_id))
            self._live[user_id] = turn
        threading.Thread(target=self._run, args=(user_id, graph_input, turn), daemon=True).start()
        return turn

    def _saved_message(self, user_id: UserId) -> str:
        """The learner message on the user's saved turn; empty on a new thread."""
        return str(self._graph.get_state(coach_config(user_id)).values.get("learner_message", ""))

    def active(self, user_id: UserId) -> ActiveTurn | None:
        """The user's live turn, or None once it has ended."""
        with self._lock:
            return self._live.get(user_id)

    def _run(self, user_id: UserId, graph_input: GraphInput, turn: ActiveTurn) -> None:
        started = time.monotonic()
        status, error_type = TurnStatus.FINISHED, None
        tally = UsageTally()
        config: RunnableConfig = {**coach_config(user_id), "callbacks": [tally]}
        try:
            for _namespace, _mode, update in self._graph.stream(
                graph_input, config, context=PlannerContext(user_id=user_id, usage=tally),
                stream_mode=_STREAM_MODES, subgraphs=True,
            ):
                assert isinstance(update, dict)
                for node, values in update.items():
                    turn.apply(node, values)
                    if node in _TURN_OPENERS:
                        logger.info("turn_start user_id=%s turn_id=%s", user_id, turn.snapshot().turn_id)
        except Exception as error:
            logger.exception(
                "turn_failed user_id=%s turn_id=%s error_type=%s",
                user_id, turn.snapshot().turn_id or _UNKNOWN, type(error).__name__,
            )
            status, error_type = TurnStatus.FAILED, type(error).__name__
        finally:
            try:
                # Logged before turn.end, so a waiter woken by ActiveTurn.wait always sees this line.
                self._log_end(user_id, turn, status, error_type, time.monotonic() - started, tally)
            finally:
                # Under the runner lock, so the user is freed in the same step the final status is set.
                with self._lock:
                    turn.end(status, error_type)
                    del self._live[user_id]

    @staticmethod
    def _log_end(
        user_id: UserId, turn: ActiveTurn, status: TurnStatus, error_type: str | None, seconds: float,
        tally: UsageTally,
    ) -> None:
        snapshot = turn.snapshot()
        line = "turn_end user_id=%s turn_id=%s status=%s halt_reason=%s duration=%.1fs tokens=%d" % (
            user_id, snapshot.turn_id or _UNKNOWN, status.value, snapshot.halt_reason or _NO_HALT_REASON, seconds,
            tally.totals().total.total,
        )
        if error_type is not None:
            line += f" error_type={error_type}"
        logger.info(line)
