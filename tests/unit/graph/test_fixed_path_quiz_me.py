"""Unit tests for the Quiz me fixed path."""

import logging
from collections.abc import Sequence

import pytest

from civica.domain.question import Question
from civica.domain.source_ref import SourceRef
from civica.graph.graph import QUIZ_ME, InputKind
from civica.graph.planner import HaltReason
from civica.reflection.displayed import DisplayKind
from tests.support.assessment import FakeChatModel
from tests.support.fixed_path import (
    assert_fixed_trace,
    assert_short_reply_only,
    expected_picks,
    fixed_fakes,
    fixed_graph,
    lesson_or_check,
    no_planner,
    press,
)
from tests.support.planner import PlannerFakes
from tests.support.planner_graph import SUGGESTED_THEME

BAD_QUIZ_REPLY = "sample-reply-that-is-not-a-question-list"
# The size the planner prompt asks for; Quiz me uses the same.
FIXED_QUIZ_SIZE = 3
QUIZ_SECTIONS_EVENT = "quiz_sections"


def cited(questions: Sequence[Question]) -> list[SourceRef]:
    return [source for question in questions for source in question.sources]


def quiz_line(caplog: pytest.LogCaptureFixture) -> dict[str, str]:
    """The fields of the turn's one quiz_sections line, from whichever module logs it."""
    (line,) = [
        dict(field.split("=", 1) for field in record.getMessage().split()[1:])
        for record in caplog.records
        if record.getMessage().split()[0] == QUIZ_SECTIONS_EVENT
    ]
    return line


class TestQuizMe:
    """The Quiz me button runs a fixed path: a quiz of picked sections on the suggested theme, and no planner."""

    def test_makes_no_planner_call_and_one_content_call(self, planner_fakes: PlannerFakes) -> None:
        fakes = fixed_fakes(planner_fakes)
        planner = no_planner()

        press(fixed_graph(fakes, planner), InputKind.QUIZ_ME)

        assert planner.invocation_count == 0
        assert fakes.content_model.invocation_count == 1

    def test_generates_a_quiz_of_the_planner_prompts_size_on_the_suggested_theme(
        self, planner_fakes: PlannerFakes
    ) -> None:
        fakes = fixed_fakes(planner_fakes)

        state = press(fixed_graph(fakes), InputKind.QUIZ_ME)

        questions = state["quiz_questions"]
        assert len(questions) == FIXED_QUIZ_SIZE
        assert {question.theme for question in questions} == {SUGGESTED_THEME}
        assert state["lesson"] is None
        assert state["halt_reason"] == HaltReason.FIXED_PATH

    def test_questions_come_from_picked_sections_not_a_search(self, planner_fakes: PlannerFakes) -> None:
        fakes = fixed_fakes(planner_fakes)
        expected = expected_picks(fakes, FIXED_QUIZ_SIZE)

        state = press(fixed_graph(fakes), InputKind.QUIZ_ME)

        assert sorted(cited(state["quiz_questions"]), key=str) == sorted(expected, key=str)
        assert fakes.retriever.calls == []

    def test_logs_the_picked_section_path(self, planner_fakes: PlannerFakes, caplog: pytest.LogCaptureFixture) -> None:
        fakes = fixed_fakes(planner_fakes)

        with caplog.at_level(logging.INFO):
            press(fixed_graph(fakes), InputKind.QUIZ_ME)

        line = quiz_line(caplog)
        assert (line["path"], line["questions"]) == ("picked", str(FIXED_QUIZ_SIZE))

    def test_records_each_questions_sources_as_displayed(self, planner_fakes: PlannerFakes) -> None:
        fakes = fixed_fakes(planner_fakes)

        state = press(fixed_graph(fakes), InputKind.QUIZ_ME)

        shown = sorted(((row.kind, row.question_id, row.source) for row in fakes.displayed_writer.rows), key=str)
        expected = [(DisplayKind.QUESTION, q.question_id, ref) for q in state["quiz_questions"] for ref in q.sources]
        assert shown == sorted(expected, key=str)
        assert shown

    def test_trace_rows_name_the_quiz_step_then_end_in_fixed_path(self, planner_fakes: PlannerFakes) -> None:
        fakes = fixed_fakes(planner_fakes)

        state = press(fixed_graph(fakes), InputKind.QUIZ_ME)

        assert_fixed_trace(fakes, [(0, QUIZ_ME, None), (1, None, HaltReason.FIXED_PATH)])
        assert [call.name for call in state["tool_calls"]] == [QUIZ_ME]

    def test_a_failed_quiz_ends_with_a_short_reply(self, planner_fakes: PlannerFakes) -> None:
        fakes = fixed_fakes(planner_fakes, FakeChatModel(canned_text=BAD_QUIZ_REPLY))

        state = press(fixed_graph(fakes), InputKind.QUIZ_ME)

        assert_short_reply_only(state)
        assert fakes.displayed_writer.rows == []

    def test_a_quiz_after_a_lesson_starts_without_the_lesson(self, planner_fakes: PlannerFakes) -> None:
        fakes = fixed_fakes(planner_fakes, lesson_or_check())
        graph = fixed_graph(fakes)
        first = press(graph, InputKind.TEACH_ME)

        second = press(graph, InputKind.QUIZ_ME)

        assert first["lesson"] is not None
        assert second["lesson"] is None
        assert len({step.turn_id for step in fakes.trace.steps}) == 2
