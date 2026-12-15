"""Unit tests for the planner loop: tool set, termination, step bound, and tool errors."""

import logging
from typing import Any

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from civica.domain.themes import THEMES_BY_SLUG
from civica.graph.planner import MAX_PLANNER_STEPS, PROFILE_KEY, SUMMARY_KEY, HaltReason, ToolCall
from civica.memory.records import LearnerProfile, SessionSummary
from civica.memory.writer import put
from tests.support.memory import WEIGHTED_CHOICE, WEIGHTED_MASTERY, seed_mastery
from tests.support.planner import (
    DEFAULT_THEME,
    GENERATE_QUIZ,
    GOAL,
    MISTAKE,
    READ_STATE,
    RECORD_OUTCOME,
    RETRIEVE_CORPUS,
    SAMPLE_KEY,
    SUGGEST_THEME,
    TEACH,
    FakePlannerModel,
    PlannerFakes,
    final_message,
    tool_call,
)
from tests.support.planner_graph import (
    FINAL_TEXT,
    FOCUS,
    HALT_REASON,
    LEARNER_MESSAGE,
    LESSON,
    NODES_LOGGER,
    QUERY,
    QUIZ_QUESTIONS,
    REPLY,
    SAMPLE_ARG_VALUE,
    SECOND_LEARNER_MESSAGE,
    SUGGESTED_THEME,
    TOOL_CALLS,
    UNKNOWN_TOOL,
    State,
    assert_fallback_reply,
    assert_one_turn,
    compile_graph,
    favor_suggested_theme,
    humans,
    invoke,
    previous_exchange,
    repeat_forever,
    run,
    scripted,
    teach,
)
from tests.support.users import USER_ID


UNKNOWN_THEME_SLUG = "sample-unknown-theme"

SUMMARY = "sample-session-summary"
OFF_TOPIC_REPLY = "Civica only covers the civics exam. It is not intended for general chat."

# Provider metadata on replies
TRUNCATED_METADATA: dict[str, Any] = {"stop_reason": "max_tokens"}  # type: ignore[explicit-any]
COMPLETE_STOP_REASONS = ("end_turn", "tool_use")

# Tool names are the contract with the planner model.
PLANNER_TOOLS = {SUGGEST_THEME, READ_STATE, RETRIEVE_CORPUS, TEACH, GENERATE_QUIZ, RECORD_OUTCOME}

# Parameters a tool may receive from the graph, never from the model.
INJECTED_PARAMS = {"user_id", "runtime"}


class TestToolSet:
    """The model is offered exactly the planner tools; none lets it pick whose memory it touches."""

    def test_offers_exactly_the_planner_tools(self, planner_fakes: PlannerFakes) -> None:
        model = scripted(final_message(FINAL_TEXT))

        run(planner_fakes, model)

        assert set(model.offered_tools()) == PLANNER_TOOLS

    def test_no_tool_takes_a_user_id_or_runtime(self, planner_fakes: PlannerFakes) -> None:
        model = scripted(final_message(FINAL_TEXT))

        run(planner_fakes, model)

        for name, parameters in model.offered_tools().items():
            assert not INJECTED_PARAMS & set(parameters.get("properties", {})), name

    @pytest.mark.parametrize("name", [RETRIEVE_CORPUS, TEACH, GENERATE_QUIZ])
    def test_theme_parameter_lists_the_official_slugs(
        self, planner_fakes: PlannerFakes, name: str
    ) -> None:
        model = scripted(final_message(FINAL_TEXT))

        run(planner_fakes, model)

        assert set(model.offered_tools()[name]["properties"]["theme"]["enum"]) == set(THEMES_BY_SLUG)


class TestScriptedTurn:
    """suggest_review_theme, teach, final message; run in order and then the loop stops."""

    @pytest.fixture()
    def model(self) -> FakePlannerModel:
        return scripted(
            tool_call(SUGGEST_THEME, "call-suggest"),
            teach("call-teach"),
            final_message(FINAL_TEXT),
        )

    def test_tools_run_in_order_with_model_supplied_args(
        self, planner_fakes: PlannerFakes, model: FakePlannerModel
    ) -> None:
        state = run(planner_fakes, model)

        assert state[TOOL_CALLS] == [
            ToolCall(name=SUGGEST_THEME, args={}),
            ToolCall(name=TEACH, args={"theme": DEFAULT_THEME.slug, "focus": FOCUS}),
        ]

    def test_final_message_ends_the_turn(
        self, planner_fakes: PlannerFakes, model: FakePlannerModel
    ) -> None:
        state = run(planner_fakes, model)

        assert state[HALT_REASON] == HaltReason.FINAL_MESSAGE
        assert state[REPLY] == FINAL_TEXT
        assert model.invocation_count == len(model.script)

    def test_lesson_is_grounded_in_the_requested_theme(
        self, planner_fakes: PlannerFakes, model: FakePlannerModel
    ) -> None:
        state = run(planner_fakes, model)

        lesson = state[LESSON]
        assert lesson is not None
        assert lesson.context_chunks
        assert {c.chunk.theme for c in lesson.context_chunks} == {DEFAULT_THEME}
        assert (FOCUS, DEFAULT_THEME) in planner_fakes.retriever.calls

    def test_model_sees_the_suggested_theme(
        self, planner_fakes: PlannerFakes, model: FakePlannerModel
    ) -> None:
        favor_suggested_theme(planner_fakes.store)

        run(planner_fakes, model)

        assert SUGGESTED_THEME.slug in model.tool_output("call-suggest")


class TestStepBound:
    """A model that never stops asking for tools is halted and the learner still gets a lesson."""

    def test_model_is_invoked_exactly_the_bound(self, planner_fakes: PlannerFakes) -> None:
        model = repeat_forever()

        run(planner_fakes, model)

        assert model.invocation_count == MAX_PLANNER_STEPS

    def test_halt_is_reported_without_raising(self, planner_fakes: PlannerFakes) -> None:
        state = run(planner_fakes, repeat_forever())

        assert state[HALT_REASON] == HaltReason.MAX_STEPS

    def test_reply_is_a_fallback_lesson_on_the_suggested_theme(
        self, planner_fakes: PlannerFakes
    ) -> None:
        favor_suggested_theme(planner_fakes.store)

        state = run(planner_fakes, repeat_forever())

        assert_fallback_reply(state)
        lesson = state[LESSON]
        assert lesson.context_chunks
        assert {c.chunk.theme for c in lesson.context_chunks} == {SUGGESTED_THEME}
        assert (SUGGESTED_THEME.display_name_fr, SUGGESTED_THEME) in planner_fakes.retriever.calls


class TestOffTopicTurn:
    """An off-topic request ends with the steering reply and no content."""

    def test_reply_only_with_no_lesson_or_quiz(self, planner_fakes: PlannerFakes) -> None:
        state = run(planner_fakes, scripted(final_message(OFF_TOPIC_REPLY)))

        assert state[HALT_REASON] == HaltReason.FINAL_MESSAGE
        assert state[REPLY] == OFF_TOPIC_REPLY
        assert state[LESSON] is None
        assert state[QUIZ_QUESTIONS] == []


def _with_stop(message: AIMessage, metadata: dict[str, Any]) -> AIMessage:  # type: ignore[explicit-any]
    """`message` as the provider returns it with `metadata` attached."""
    return message.model_copy(update={"response_metadata": metadata})


def _nodes_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == NODES_LOGGER and record.levelno >= logging.WARNING
    ]


class TestTruncatedPlannerResponse:
    """A planner reply cut off at the token cap is reported in the logs, and the turn goes on."""

    def test_warns_when_a_tool_call_reply_hit_the_token_cap(
        self, planner_fakes: PlannerFakes, caplog: pytest.LogCaptureFixture
    ) -> None:
        model = scripted(
            _with_stop(tool_call(SUGGEST_THEME, "call-suggest"), TRUNCATED_METADATA),
            final_message(FINAL_TEXT),
        )

        with caplog.at_level(logging.WARNING):
            run(planner_fakes, model)

        assert _nodes_warnings(caplog)

    def test_warns_when_a_final_reply_hit_the_token_cap(
        self, planner_fakes: PlannerFakes, caplog: pytest.LogCaptureFixture
    ) -> None:
        model = scripted(_with_stop(final_message(FINAL_TEXT), TRUNCATED_METADATA))

        with caplog.at_level(logging.WARNING):
            run(planner_fakes, model)

        assert _nodes_warnings(caplog)

    @pytest.mark.parametrize("stop_reason", COMPLETE_STOP_REASONS)
    def test_does_not_warn_when_replies_finished_normally(
        self, planner_fakes: PlannerFakes, caplog: pytest.LogCaptureFixture, stop_reason: str
    ) -> None:
        metadata = {"stop_reason": stop_reason}
        model = scripted(
            _with_stop(tool_call(SUGGEST_THEME, "call-suggest"), metadata),
            _with_stop(final_message(FINAL_TEXT), metadata),
        )

        with caplog.at_level(logging.WARNING):
            run(planner_fakes, model)

        assert not _nodes_warnings(caplog)

    def test_warning_leaves_out_learner_text_and_tool_calls(
        self, planner_fakes: PlannerFakes, caplog: pytest.LogCaptureFixture
    ) -> None:
        truncated = tool_call(UNKNOWN_TOOL, "call-unknown", sample_arg=SAMPLE_ARG_VALUE)
        model = scripted(_with_stop(truncated, TRUNCATED_METADATA), final_message(FINAL_TEXT))

        with caplog.at_level(logging.WARNING):
            run(planner_fakes, model)

        warnings = _nodes_warnings(caplog)
        assert warnings
        for secret in (LEARNER_MESSAGE, UNKNOWN_TOOL, "sample_arg", SAMPLE_ARG_VALUE):
            assert all(secret not in warning for warning in warnings)

    def test_truncated_tool_call_still_runs_and_the_turn_completes(
        self, planner_fakes: PlannerFakes
    ) -> None:
        model = scripted(
            _with_stop(tool_call(SUGGEST_THEME, "call-suggest"), TRUNCATED_METADATA),
            final_message(FINAL_TEXT),
        )

        state = run(planner_fakes, model)

        assert state[TOOL_CALLS] == [ToolCall(name=SUGGEST_THEME, args={})]
        assert state[REPLY] == FINAL_TEXT
        assert state[HALT_REASON] == HaltReason.FINAL_MESSAGE

    def test_truncated_final_reply_is_still_the_reply(self, planner_fakes: PlannerFakes) -> None:
        state = run(planner_fakes, scripted(_with_stop(final_message(FINAL_TEXT), TRUNCATED_METADATA)))

        assert state[REPLY] == FINAL_TEXT
        assert state[HALT_REASON] == HaltReason.FINAL_MESSAGE


class TestTurnsOnOneThread:
    """Each turn on a thread starts fresh: a full step budget and only the bounded previous exchange."""

    @pytest.fixture()
    def model(self) -> FakePlannerModel:
        return repeat_forever()

    @pytest.fixture()
    def states(self, planner_fakes: PlannerFakes, model: FakePlannerModel) -> list[State]:
        graph = compile_graph(planner_fakes, model)
        return [
            invoke(graph, learner_message=LEARNER_MESSAGE),
            invoke(graph, learner_message=SECOND_LEARNER_MESSAGE),
        ]

    def test_second_turn_gets_the_full_step_budget(
        self, model: FakePlannerModel, states: list[State]
    ) -> None:
        assert model.invocation_count == 2 * MAX_PLANNER_STEPS
        assert [s[HALT_REASON] for s in states] == [HaltReason.MAX_STEPS, HaltReason.MAX_STEPS]

    def test_second_turn_sees_only_the_previous_exchange_not_its_tool_calls(
        self, model: FakePlannerModel, states: list[State]
    ) -> None:
        for messages in model.received[MAX_PLANNER_STEPS:]:
            learner, _ = previous_exchange(messages)
            assert learner == LEARNER_MESSAGE
            assert humans(messages) == [LEARNER_MESSAGE, SECOND_LEARNER_MESSAGE]
            current = messages[3]
            assert isinstance(current, HumanMessage)
            assert current.content == SECOND_LEARNER_MESSAGE

    def test_each_turn_is_traced_on_its_own(
        self, planner_fakes: PlannerFakes, states: list[State]
    ) -> None:
        steps = planner_fakes.trace.steps
        turn_ids = list(dict.fromkeys(s.turn_id for s in steps))

        assert len(turn_ids) == 2
        for turn_id, state in zip(turn_ids, states, strict=True):
            turn = [s for s in steps if s.turn_id == turn_id]
            assert_one_turn(turn, HaltReason.MAX_STEPS, tool_call_count=len(state[TOOL_CALLS]))


class TestReviewSuggestion:
    """suggest_review_theme and the halt fallback use the weighted review heuristic with its tie-break."""

    def test_tool_weights_mastery_by_exam_share(self, planner_fakes: PlannerFakes) -> None:
        seed_mastery(planner_fakes.store, USER_ID, WEIGHTED_MASTERY)
        model = scripted(tool_call(SUGGEST_THEME, "call-suggest"), final_message(FINAL_TEXT))

        run(planner_fakes, model)

        assert model.tool_output("call-suggest") == WEIGHTED_CHOICE.slug

    def test_tool_breaks_ties_with_a_mistake(self, planner_fakes: PlannerFakes) -> None:
        put(USER_ID, SAMPLE_KEY, MISTAKE, planner_fakes.store)
        model = scripted(tool_call(SUGGEST_THEME, "call-suggest"), final_message(FINAL_TEXT))

        run(planner_fakes, model)

        assert model.tool_output("call-suggest") == MISTAKE.theme.slug

    def test_fallback_lesson_uses_the_weighted_heuristic(self, planner_fakes: PlannerFakes) -> None:
        seed_mastery(planner_fakes.store, USER_ID, WEIGHTED_MASTERY)

        state = run(planner_fakes, repeat_forever())

        assert state[LESSON] is not None
        assert {c.chunk.theme for c in state[LESSON].context_chunks} == {WEIGHTED_CHOICE}


class TestBadToolArguments:
    """An unknown theme slug becomes an error message for the model; the turn carries on."""

    def test_unknown_theme_in_teach_is_reported_and_turn_completes(
        self, planner_fakes: PlannerFakes
    ) -> None:
        model = scripted(teach("call-teach", UNKNOWN_THEME_SLUG), final_message(FINAL_TEXT))

        state = run(planner_fakes, model)

        assert state[HALT_REASON] == HaltReason.FINAL_MESSAGE
        assert state[REPLY] == FINAL_TEXT
        assert state[LESSON] is None
        assert DEFAULT_THEME.slug in model.tool_output("call-teach")
        assert planner_fakes.retriever.calls == []
        assert planner_fakes.content_model.invocation_count == 0


class TestReadTools:
    """retrieve_corpus and read_learner_state hand their results back to the model."""

    def test_retrieve_corpus_returns_passages_for_theme_and_query(
        self, planner_fakes: PlannerFakes
    ) -> None:
        model = scripted(
            tool_call(RETRIEVE_CORPUS, "call-retrieve", theme=DEFAULT_THEME.slug, query=QUERY),
            final_message(FINAL_TEXT),
        )

        run(planner_fakes, model)

        assert (QUERY, DEFAULT_THEME) in planner_fakes.retriever.calls
        output = model.tool_output("call-retrieve")
        for chunk in planner_fakes.retriever.chunks(DEFAULT_THEME):
            assert chunk.chunk.text in output

    def test_read_learner_state_shows_the_goal(self, planner_fakes: PlannerFakes) -> None:
        put(USER_ID, PROFILE_KEY, LearnerProfile(goal=GOAL), planner_fakes.store)
        model = scripted(tool_call(READ_STATE, "call-state"), final_message(FINAL_TEXT))

        run(planner_fakes, model)

        assert GOAL in model.tool_output("call-state")

    def test_read_learner_state_shows_the_last_session(self, planner_fakes: PlannerFakes) -> None:
        put(USER_ID, SUMMARY_KEY, SessionSummary(summary=SUMMARY), planner_fakes.store)
        model = scripted(tool_call(READ_STATE, "call-state"), final_message(FINAL_TEXT))

        run(planner_fakes, model)

        assert SUMMARY in model.tool_output("call-state")
