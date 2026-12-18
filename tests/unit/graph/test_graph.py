"""Unit tests for civica.graph.graph.

The graph runs on an InMemorySaver and an InMemoryStore with every planner seam faked.
No calls to network or database.
"""

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from civica.assessment.grounding import QuizGrounding
from civica.graph.graph import InputKind, build_graph
from civica.graph.nodes import PLANNER_MODEL, PlannerContext
from civica.graph.planner import SUMMARY_KEY, HaltReason, ToolCall
from civica.memory.checkpointer import state_serializer
from civica.memory.records import SessionSummary, TopicMastery
from civica.memory.writer import get, list_records
from tests.support.fixed_path import (
    CHECK_STEM,
    TEACH_ME_TEXT,
    Graph,
    coach_turn,
    fixed_fakes,
    fixed_graph,
    lesson_or_check,
    press,
)
from tests.support.planner import (
    DEFAULT_THEME,
    RECORD_OUTCOME,
    TEACH,
    FakePlannerModel,
    PlannerFakes,
    final_message,
    planner_deps,
    tool_call,
)
from tests.support.planner_graph import (
    FINAL_TEXT,
    FOCUS,
    LEARNER_MESSAGE,
    LESSON_TEXT,
    QUIZ_SIZE,
    SUGGESTED_THEME,
    THREAD_ID,
    TOPIC_MASTERY_ARGS,
    UNKNOWN_KIND,
    State,
    empty_retrieval,
    quiz,
    repeat_forever,
    scripted,
    teach,
)
from tests.support.users import USER_ID

CONFIG = {"configurable": {"thread_id": THREAD_ID}}
UNKNOWN_THEME_SLUG = "sample-unknown-theme"
PLANNER_SUMMARY = "sample-planner-summary"
FOLLOW_UP_TEXT = "sample-follow-up-message"


def _compile(fakes: PlannerFakes, model: FakePlannerModel) -> Graph:
    return build_graph(planner_deps(fakes, model), checkpointer=InMemorySaver())


def _input(kind: str = InputKind.MESSAGE) -> dict[str, str]:
    return {"kind": kind, "learner_message": LEARNER_MESSAGE}


def _invoke(graph: Graph) -> State:
    state: State = graph.invoke(_input(), config=CONFIG, context=PlannerContext(user_id=USER_ID))
    return state


def _summary(fakes: PlannerFakes) -> str:
    record = get(USER_ID, SUMMARY_KEY, SessionSummary, fakes.store)
    assert record is not None, "memory_writer wrote no session summary"
    return record.summary


# ---------------------------------------------------------------------------
# Routing and output contract
# ---------------------------------------------------------------------------


class TestRouting:
    """Every turn enters by kind; a message runs the planner."""

    def test_message_runs_the_planner_and_returns_its_outputs(
        self, planner_fakes: PlannerFakes
    ) -> None:
        model = scripted(teach("call-teach"), final_message(FINAL_TEXT))

        state = _invoke(_compile(planner_fakes, model))

        assert state["reply"] == FINAL_TEXT
        assert state["halt_reason"] == HaltReason.FINAL_MESSAGE
        assert state["tool_calls"] == [
            ToolCall(name=TEACH, args={"theme": DEFAULT_THEME.slug, "focus": FOCUS})
        ]
        assert state["lesson"] is not None
        assert state["quiz_questions"] == []
        assert state["quiz_grounding"] is None

    def test_quiz_turn_checkpoint_holds_the_quiz_grounding(self, planner_fakes: PlannerFakes) -> None:
        model = scripted(quiz("call-quiz", QUIZ_SIZE), final_message(FINAL_TEXT))
        graph = build_graph(planner_deps(planner_fakes, model), checkpointer=InMemorySaver(serde=state_serializer()))

        _invoke(graph)

        values = graph.get_state(CONFIG).values
        assert isinstance(values["quiz_grounding"], QuizGrounding)
        assert len(values["quiz_grounding"].questions) == len(values["quiz_questions"]) == QUIZ_SIZE

    def test_turn_result_is_readable_from_the_checkpoint_after_streaming(
        self, planner_fakes: PlannerFakes
    ) -> None:
        graph = _compile(planner_fakes, scripted(final_message(FINAL_TEXT)))

        list(graph.stream(_input(), config=CONFIG, context=PlannerContext(user_id=USER_ID)))

        assert graph.get_state(CONFIG).values["reply"] == FINAL_TEXT

    def test_each_planner_step_streams_from_the_subgraph(self, planner_fakes: PlannerFakes) -> None:
        graph = _compile(planner_fakes, scripted(final_message(FINAL_TEXT)))

        updates = graph.stream(
            _input(), config=CONFIG, context=PlannerContext(user_id=USER_ID), subgraphs=True
        )

        assert any(PLANNER_MODEL in update for _, update in updates)

    def test_unknown_kind_is_refused(self, planner_fakes: PlannerFakes) -> None:
        graph = _compile(planner_fakes, scripted(final_message(FINAL_TEXT)))

        with pytest.raises(ValueError, match=UNKNOWN_KIND):
            graph.invoke(
                _input(UNKNOWN_KIND), config=CONFIG, context=PlannerContext(user_id=USER_ID)
            )


# ---------------------------------------------------------------------------
# memory_writer
# ---------------------------------------------------------------------------


class TestSessionSummary:
    """Every path ends at memory_writer, which recaps what the turn actually delivered."""

    def test_names_the_theme_of_a_grounded_lesson(self, planner_fakes: PlannerFakes) -> None:
        _invoke(_compile(planner_fakes, scripted(teach("call-teach"), final_message(FINAL_TEXT))))

        assert DEFAULT_THEME.slug in _summary(planner_fakes)

    def test_reports_a_lesson_without_official_material(self, planner_fakes: PlannerFakes) -> None:
        fakes = empty_retrieval(planner_fakes)

        _invoke(_compile(fakes, scripted(teach("call-teach"), final_message(FINAL_TEXT))))

        assert "no official material" in _summary(fakes).lower()

    def test_names_the_quiz_theme_and_size(self, planner_fakes: PlannerFakes) -> None:
        _invoke(_compile(planner_fakes, scripted(quiz("call-quiz", QUIZ_SIZE), final_message(FINAL_TEXT))))

        summary = _summary(planner_fakes)
        assert DEFAULT_THEME.slug in summary
        assert str(QUIZ_SIZE) in summary

    def test_turn_without_a_lesson_or_quiz_still_writes_a_summary(
        self, planner_fakes: PlannerFakes
    ) -> None:
        _invoke(_compile(planner_fakes, scripted(final_message(FINAL_TEXT))))

        assert _summary(planner_fakes)

    def test_failed_tool_call_is_not_reported_as_delivered(self, planner_fakes: PlannerFakes) -> None:
        model = scripted(teach("call-teach", UNKNOWN_THEME_SLUG), final_message(FINAL_TEXT))

        _invoke(_compile(planner_fakes, model))

        assert UNKNOWN_THEME_SLUG not in _summary(planner_fakes)

    def test_turn_halted_at_the_step_bound_reports_the_halt(
        self, planner_fakes: PlannerFakes
    ) -> None:
        _invoke(_compile(planner_fakes, repeat_forever()))

        assert HaltReason.MAX_STEPS.value in _summary(planner_fakes)

    def test_forbidden_write_writes_the_summary_but_not_the_mastery(
        self, planner_fakes: PlannerFakes
    ) -> None:
        forbidden = tool_call(RECORD_OUTCOME, "call-forbidden", **TOPIC_MASTERY_ARGS)

        _invoke(_compile(planner_fakes, scripted(forbidden)))

        assert HaltReason.FORBIDDEN_WRITE.value in _summary(planner_fakes)
        assert list_records(USER_ID, TopicMastery, planner_fakes.store) == []

    def test_later_turn_replaces_the_summary(self, planner_fakes: PlannerFakes) -> None:
        model = scripted(
            teach("call-teach"), final_message(FINAL_TEXT), final_message(FINAL_TEXT)
        )
        graph = _compile(planner_fakes, model)

        _invoke(graph)
        first = _summary(planner_fakes)
        _invoke(graph)

        assert _summary(planner_fakes) != first
        assert len(list_records(USER_ID, SessionSummary, planner_fakes.store)) == 1

    def test_replaces_a_summary_the_planner_wrote_this_turn(
        self, planner_fakes: PlannerFakes
    ) -> None:
        planner_write = tool_call(
            RECORD_OUTCOME,
            "call-record",
            kind="session_summary",
            key=SUMMARY_KEY,
            value={"summary": PLANNER_SUMMARY},
        )

        _invoke(_compile(planner_fakes, scripted(planner_write, final_message(FINAL_TEXT))))

        assert _summary(planner_fakes) != PLANNER_SUMMARY


class TestFixedPathMemory:
    """Button turns end at memory_writer on the coach thread, like typed turns."""

    def test_a_typed_follow_up_sees_the_lesson_as_the_previous_exchange(self, planner_fakes: PlannerFakes) -> None:
        fakes = fixed_fakes(planner_fakes, lesson_or_check())
        planner = scripted(final_message(FINAL_TEXT))
        graph = fixed_graph(fakes, planner)
        press(graph, InputKind.TEACH_ME)

        coach_turn(graph, InputKind.MESSAGE, FOLLOW_UP_TEXT)

        (call,) = planner.received
        prompt = "\n".join(str(message.content) for message in call)
        assert TEACH_ME_TEXT in prompt
        assert LESSON_TEXT in prompt
        assert CHECK_STEM in prompt

    def test_a_typed_follow_up_sees_the_quiz_as_the_previous_exchange(self, planner_fakes: PlannerFakes) -> None:
        fakes = fixed_fakes(planner_fakes)
        planner = scripted(final_message(FINAL_TEXT))
        graph = fixed_graph(fakes, planner)
        quiz_turn = press(graph, InputKind.QUIZ_ME)

        coach_turn(graph, InputKind.MESSAGE, FOLLOW_UP_TEXT)

        (call,) = planner.received
        prompt = "\n".join(str(message.content) for message in call)
        assert quiz_turn["quiz_questions"]
        assert all(question.text in prompt for question in quiz_turn["quiz_questions"])

    @pytest.mark.parametrize("kind", [InputKind.TEACH_ME, InputKind.QUIZ_ME], ids=["teach-me", "quiz-me"])
    def test_writes_a_session_summary_without_reporting_an_early_end(
        self, planner_fakes: PlannerFakes, kind: InputKind
    ) -> None:
        fakes = fixed_fakes(planner_fakes, lesson_or_check() if kind is InputKind.TEACH_ME else None)

        press(fixed_graph(fakes), kind)

        summary = _summary(fakes)
        assert SUGGESTED_THEME.slug in summary
        assert HaltReason.FIXED_PATH.value not in summary
        assert "ended early" not in summary.lower()
