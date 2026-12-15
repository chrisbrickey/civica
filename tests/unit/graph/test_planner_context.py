"""Unit tests for the previous exchange a follow-up planner turn sees."""

import re
from collections.abc import Callable
from dataclasses import replace

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from civica.graph.planner import LESSON_EXCERPT_LIMIT, MAX_PLANNER_STEPS
from tests.support.assessment import SAMPLE_OPTIONS, FakeChatModel, explanation_for
from tests.support.planner import (
    PLANNER_FAILURE_TEXT,
    RECORD_OUTCOME,
    SUGGEST_THEME,
    ControlledPlannerModel,
    PlannerFakes,
    final_message,
    tool_call,
)
from tests.support.planner_graph import (
    ANSWER_FIELD,
    FINAL_TEXT,
    LEARNER_MESSAGE,
    LESSON_TEXT,
    QUIZ_QUESTIONS,
    QUIZ_SIZE,
    SECOND_FINAL_TEXT,
    SECOND_LEARNER_MESSAGE,
    TOPIC_MASTERY_ARGS,
    compile_graph,
    humans,
    invoke,
    previous_exchange,
    quiz,
    run,
    scripted,
    teach,
)


THIRD_LEARNER_MESSAGE = "sample-learner-message-003"

THIRD_FINAL_TEXT = "sample-third-final-reply"

# A lesson exactly at the excerpt limit, then text that must be cut from the previous exchange.
LESSON_AT_LIMIT = ("sample-lesson-head-" * LESSON_EXCERPT_LIMIT)[:LESSON_EXCERPT_LIMIT]
LESSON_TAIL = "sample-text-beyond-the-limit"


def _context_text(messages: list[BaseMessage]) -> str:
    """Every non-system message of one model call, joined."""
    return "\n".join(str(m.content) for m in messages if not isinstance(m, SystemMessage))


def _fallback_by_forbidden_write() -> tuple[AIMessage, ...]:
    return (tool_call(RECORD_OUTCOME, "call-record", **TOPIC_MASTERY_ARGS),)


def _fallback_by_step_bound() -> tuple[AIMessage, ...]:
    return tuple(tool_call(SUGGEST_THEME, f"call-suggest-{i}") for i in range(MAX_PLANNER_STEPS))


class TestPreviousExchange:
    """The next turn's model calls see the last completed exchange, bounded and without answers."""

    def test_next_turn_sees_the_previous_message_and_reply_on_every_call(
        self, planner_fakes: PlannerFakes
    ) -> None:
        model = scripted(
            final_message(FINAL_TEXT),
            tool_call(SUGGEST_THEME, "call-suggest"),
            final_message(SECOND_FINAL_TEXT),
        )
        graph = compile_graph(planner_fakes, model)

        invoke(graph)
        invoke(graph, learner_message=SECOND_LEARNER_MESSAGE)

        for messages in model.received[1:]:
            learner, coach = previous_exchange(messages)
            assert learner == LEARNER_MESSAGE
            assert FINAL_TEXT in coach
            assert humans(messages) == [LEARNER_MESSAGE, SECOND_LEARNER_MESSAGE]

    def test_first_turn_on_a_thread_has_no_previous_exchange(self, planner_fakes: PlannerFakes) -> None:
        model = scripted(final_message(FINAL_TEXT))

        run(planner_fakes, model)

        (messages,) = model.received
        assert [type(m) for m in messages] == [SystemMessage, HumanMessage]

    def test_quiz_stems_are_numbered_as_displayed_without_options_or_answers(
        self, planner_fakes: PlannerFakes
    ) -> None:
        model = scripted(
            quiz("call-quiz", QUIZ_SIZE), final_message(FINAL_TEXT), final_message(SECOND_FINAL_TEXT)
        )
        graph = compile_graph(planner_fakes, model)

        questions = invoke(graph)[QUIZ_QUESTIONS]
        invoke(graph, learner_message=SECOND_LEARNER_MESSAGE)

        messages = model.received[-1]
        _, coach = previous_exchange(messages)
        assert len(questions) == QUIZ_SIZE
        for number, question in enumerate(questions, start=1):
            assert re.search(rf"\b{number}[.):]\s*{re.escape(question.text)}", coach), coach
        context = _context_text(messages)
        assert all(option not in context for option in SAMPLE_OPTIONS)
        assert all(explanation_for(q.text) not in context for q in questions)
        assert ANSWER_FIELD.search(context) is None, context

    def test_lesson_at_the_limit_is_kept_whole(self, planner_fakes: PlannerFakes) -> None:
        fakes = replace(planner_fakes, content_model=FakeChatModel(canned_text=LESSON_AT_LIMIT))
        model = scripted(
            teach("call-teach"), final_message(FINAL_TEXT), final_message(SECOND_FINAL_TEXT)
        )
        graph = compile_graph(fakes, model)

        invoke(graph)
        invoke(graph, learner_message=SECOND_LEARNER_MESSAGE)

        _, coach = previous_exchange(model.received[-1])
        assert LESSON_AT_LIMIT in coach

    def test_lesson_beyond_the_limit_is_cut(self, planner_fakes: PlannerFakes) -> None:
        long_lesson = LESSON_AT_LIMIT + LESSON_TAIL
        fakes = replace(planner_fakes, content_model=FakeChatModel(canned_text=long_lesson))
        model = scripted(
            teach("call-teach"), final_message(FINAL_TEXT), final_message(SECOND_FINAL_TEXT)
        )
        graph = compile_graph(fakes, model)

        invoke(graph)
        invoke(graph, learner_message=SECOND_LEARNER_MESSAGE)

        messages = model.received[-1]
        _, coach = previous_exchange(messages)
        assert LESSON_AT_LIMIT in coach
        assert LESSON_TAIL not in _context_text(messages)

    def test_failed_turn_leaves_the_last_good_exchange(self, planner_fakes: PlannerFakes) -> None:
        model = ControlledPlannerModel(
            script=(
                final_message(FINAL_TEXT),
                final_message(SECOND_FINAL_TEXT),
                final_message(THIRD_FINAL_TEXT),
            ),
            fail_at_call=1,
        )
        graph = compile_graph(planner_fakes, model)

        invoke(graph)
        with pytest.raises(RuntimeError, match=PLANNER_FAILURE_TEXT):
            invoke(graph, learner_message=SECOND_LEARNER_MESSAGE)
        invoke(graph, learner_message=THIRD_LEARNER_MESSAGE)

        messages = model.received[-1]
        learner, coach = previous_exchange(messages)
        assert learner == LEARNER_MESSAGE
        assert FINAL_TEXT in coach
        assert humans(messages) == [LEARNER_MESSAGE, THIRD_LEARNER_MESSAGE]

    @pytest.mark.parametrize(
        "fallback_turn",
        [_fallback_by_forbidden_write, _fallback_by_step_bound],
        ids=["forbidden-write", "step-bound"],
    )
    def test_fallback_turn_counts_and_its_lesson_appears_once(
        self, planner_fakes: PlannerFakes, fallback_turn: Callable[[], tuple[AIMessage, ...]]
    ) -> None:
        fakes = replace(planner_fakes, content_model=FakeChatModel(canned_text=LESSON_TEXT))
        model = scripted(*fallback_turn(), final_message(SECOND_FINAL_TEXT))
        graph = compile_graph(fakes, model)

        invoke(graph)
        invoke(graph, learner_message=SECOND_LEARNER_MESSAGE)

        messages = model.received[-1]
        learner, _ = previous_exchange(messages)
        assert learner == LEARNER_MESSAGE
        assert _context_text(messages).count(LESSON_TEXT) == 1
