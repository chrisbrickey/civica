"""Unit tests for the planner trace rows each turn writes."""

from civica.graph.planner import HaltReason, ToolCall
from civica.graph.trace import TraceStep
from tests.support.planner import (
    DEFAULT_THEME,
    READ_STATE,
    RECORD_OUTCOME,
    SUGGEST_THEME,
    TEACH,
    PlannerFakes,
    final_message,
    parallel_tool_calls,
    tool_call,
)
from tests.support.planner_graph import (
    FINAL_TEXT,
    FOCUS,
    LESSON,
    QUIZ_GROUNDING,
    QUIZ_QUESTIONS,
    QUIZ_SIZE,
    SAMPLE_ARG_VALUE,
    SECOND_LEARNER_MESSAGE,
    TOOL_CALLS,
    TOPIC_MASTERY_ARGS,
    UNKNOWN_TOOL,
    assert_one_turn,
    by_step,
    compile_graph,
    invoke,
    quiz,
    repeat_forever,
    run,
    scripted,
    teach,
)


def _step_calls(steps: list[TraceStep]) -> list[tuple[str | None, dict[str, object] | None]]:
    """(tool_name, tool_args) of every non-terminal row, in step_index order."""
    return [
        (s.tool_name, dict(s.tool_args) if s.tool_args is not None else None)
        for s in by_step(steps)
        if s.halt_reason is None
    ]


class TestTraceScriptedTurn:
    """suggest, teach, final: two step rows with the model's args, then a FINAL_MESSAGE row."""

    def test_rows_follow_the_tool_calls_in_order(self, planner_fakes: PlannerFakes) -> None:
        model = scripted(
            tool_call(SUGGEST_THEME, "call-suggest"),
            teach("call-teach"),
            final_message(FINAL_TEXT),
        )

        run(planner_fakes, model)

        steps = planner_fakes.trace.steps
        assert_one_turn(steps, HaltReason.FINAL_MESSAGE, tool_call_count=2)
        assert _step_calls(steps) == [
            (SUGGEST_THEME, {}),
            (TEACH, {"theme": DEFAULT_THEME.slug, "focus": FOCUS}),
        ]

    def test_calls_in_one_reply_are_numbered_in_listing_order(
        self, planner_fakes: PlannerFakes
    ) -> None:
        """Calls of one reply may run concurrently; step_index still follows the model's listing."""
        model = scripted(
            parallel_tool_calls(tool_call(SUGGEST_THEME, "call-suggest"), tool_call(READ_STATE, "call-state")),
            teach("call-teach"),
            final_message(FINAL_TEXT),
        )

        state = run(planner_fakes, model)

        steps = planner_fakes.trace.steps
        assert_one_turn(steps, HaltReason.FINAL_MESSAGE, tool_call_count=3)
        assert _step_calls(steps) == [
            (SUGGEST_THEME, {}),
            (READ_STATE, {}),
            (TEACH, {"theme": DEFAULT_THEME.slug, "focus": FOCUS}),
        ]
        assert state[TOOL_CALLS] == [
            ToolCall(name=SUGGEST_THEME, args={}),
            ToolCall(name=READ_STATE, args={}),
            ToolCall(name=TEACH, args={"theme": DEFAULT_THEME.slug, "focus": FOCUS}),
        ]

    def test_unknown_tool_is_recorded_as_requested(self, planner_fakes: PlannerFakes) -> None:
        model = scripted(
            tool_call(UNKNOWN_TOOL, "call-unknown", sample_arg=SAMPLE_ARG_VALUE),
            final_message(FINAL_TEXT),
        )

        run(planner_fakes, model)

        steps = planner_fakes.trace.steps
        assert_one_turn(steps, HaltReason.FINAL_MESSAGE, tool_call_count=1)
        assert _step_calls(steps) == [(UNKNOWN_TOOL, {"sample_arg": SAMPLE_ARG_VALUE})]

    def test_zero_tool_turn_writes_only_the_terminal_row(self, planner_fakes: PlannerFakes) -> None:
        run(planner_fakes, scripted(final_message(FINAL_TEXT)))

        assert_one_turn(planner_fakes.trace.steps, HaltReason.FINAL_MESSAGE, tool_call_count=0)

    def test_each_turn_on_a_thread_gets_its_own_turn_id(self, planner_fakes: PlannerFakes) -> None:
        graph = compile_graph(planner_fakes, scripted(final_message(FINAL_TEXT), final_message(FINAL_TEXT)))

        invoke(graph)
        invoke(graph, learner_message=SECOND_LEARNER_MESSAGE)

        first, second = planner_fakes.trace.steps
        assert first.turn_id != second.turn_id


class TestTurnReset:
    """A turn's lesson, quiz and tool calls do not leak into the next turn on the same thread."""

    def test_second_turn_starts_without_the_first_turns_outputs(
        self, planner_fakes: PlannerFakes
    ) -> None:
        # The quiz runs before the lesson, so it is searched and carries a grounding record to reset.
        model = scripted(
            quiz("call-quiz", QUIZ_SIZE),
            teach("call-teach"),
            final_message(FINAL_TEXT),
            final_message(FINAL_TEXT),
        )
        graph = compile_graph(planner_fakes, model)

        first = invoke(graph)
        second = invoke(graph, learner_message=SECOND_LEARNER_MESSAGE)

        assert first[LESSON] is not None
        assert first[QUIZ_QUESTIONS]
        assert first[QUIZ_GROUNDING] is not None
        assert second[LESSON] is None
        assert second[QUIZ_QUESTIONS] == []
        assert second[QUIZ_GROUNDING] is None
        assert second[TOOL_CALLS] == []


class TestTraceStepBound:
    """A turn halted at MAX_PLANNER_STEPS ends in a MAX_STEPS row after the calls actually made."""

    def test_terminal_row_is_max_steps(self, planner_fakes: PlannerFakes) -> None:
        state = run(planner_fakes, repeat_forever())

        steps = planner_fakes.trace.steps
        assert_one_turn(steps, HaltReason.MAX_STEPS, tool_call_count=len(state[TOOL_CALLS]))
        assert _step_calls(steps) == [(c.name, dict(c.args)) for c in state[TOOL_CALLS]]


class TestTraceForbiddenWrite:
    """A refused write is traced as a step, then the turn ends in one FORBIDDEN_WRITE row."""

    def test_forbidden_write_is_traced_then_halts(self, planner_fakes: PlannerFakes) -> None:
        model = scripted(tool_call(RECORD_OUTCOME, "call-record", **TOPIC_MASTERY_ARGS), final_message(FINAL_TEXT))

        run(planner_fakes, model)

        steps = planner_fakes.trace.steps
        assert_one_turn(steps, HaltReason.FORBIDDEN_WRITE, tool_call_count=1)
        assert _step_calls(steps) == [(RECORD_OUTCOME, TOPIC_MASTERY_ARGS)]
