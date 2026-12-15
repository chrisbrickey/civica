"""Unit tests for the lessons and quizzes the planner generates."""

import re
from dataclasses import replace

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from civica.assessment.grounding import QuizGrounding
from civica.explanation.prompts import WordLimits
from civica.graph.nodes import build_planner_graph
from civica.graph.planner import MAX_QUIZ_QUESTIONS, HaltReason
from tests.support.assessment import explanation_for, reject_all_critic
from tests.support.planner import (
    DEFAULT_THEME,
    GENERATE_QUIZ,
    RECORD_OUTCOME,
    TEACH,
    FakePlannerModel,
    PlannerFakes,
    final_message,
    planner_deps,
    tool_call,
)
from tests.support.planner_graph import (
    ANSWER_FIELD,
    COMPREHENSION_CHECK_SIZE,
    FINAL_TEXT,
    FOCUS,
    HALT_REASON,
    LESSON,
    QUIZ_GROUNDING,
    QUIZ_QUESTIONS,
    QUIZ_SIZE,
    REPLY,
    invoke,
    quiz,
    repeat_forever,
    run,
    scripted,
    teach,
)


# Word limits the content model must receive, pinned as literals.
LESSON_WORD_RULE = "150 words"
BRIEF_WORD_RULE = "80 words"
INJECTED_WORD_LIMITS = WordLimits(lesson=42, brief=7)
INJECTED_LESSON_RULE = "42 words"
INJECTED_BRIEF_RULE = "7 words"
BRIEF = "brief"


class TestLessonLength:
    """teach asks for a full lesson by default and a short answer when the model sets brief."""

    def test_brief_is_an_optional_boolean_of_teach(self, planner_fakes: PlannerFakes) -> None:
        model = scripted(final_message(FINAL_TEXT))

        run(planner_fakes, model)

        parameters = model.offered_tools()[TEACH]
        assert parameters["properties"][BRIEF]["type"] == "boolean"
        assert BRIEF not in parameters.get("required", [])

    def test_teach_sends_the_lesson_word_limit(self, planner_fakes: PlannerFakes) -> None:
        run(planner_fakes, scripted(teach("call-teach"), final_message(FINAL_TEXT)))

        assert LESSON_WORD_RULE in planner_fakes.content_model.system_text(0)

    def test_brief_teach_sends_only_the_brief_word_limit(self, planner_fakes: PlannerFakes) -> None:
        brief_teach = tool_call(TEACH, "call-teach", theme=DEFAULT_THEME.slug, focus=FOCUS, brief=True)

        run(planner_fakes, scripted(brief_teach, final_message(FINAL_TEXT)))

        system_text = planner_fakes.content_model.system_text(0)
        assert BRIEF_WORD_RULE in system_text
        assert LESSON_WORD_RULE not in system_text

    def test_fallback_lesson_keeps_the_lesson_word_limit(self, planner_fakes: PlannerFakes) -> None:
        run(planner_fakes, repeat_forever())

        assert LESSON_WORD_RULE in planner_fakes.content_model.system_text(0)

    def test_teach_sends_the_injected_word_limits(self, planner_fakes: PlannerFakes) -> None:
        brief_teach = tool_call(TEACH, "call-brief", theme=DEFAULT_THEME.slug, focus=FOCUS, brief=True)
        model = scripted(teach("call-teach"), brief_teach, final_message(FINAL_TEXT))
        deps = replace(planner_deps(planner_fakes, model), word_limits=INJECTED_WORD_LIMITS)
        graph = build_planner_graph(deps).compile(checkpointer=InMemorySaver(), store=planner_fakes.store)

        invoke(graph)

        assert INJECTED_LESSON_RULE in planner_fakes.content_model.system_text(0)
        assert INJECTED_BRIEF_RULE in planner_fakes.content_model.system_text(1)


class TestComprehensionCheck:
    """teach then generate_quiz(n=1): a critic that rejects everything ends the turn after the lesson."""

    def test_system_prompt_asks_for_a_check_after_teach(self, planner_fakes: PlannerFakes) -> None:
        """A prompt convention, not a code path: the model is told to quiz once on what it taught."""
        model = scripted(final_message(FINAL_TEXT))

        run(planner_fakes, model)

        check = re.compile(rf"\b{TEACH}\b.*\b{GENERATE_QUIZ}\(\w+, n={COMPREHENSION_CHECK_SIZE}\)")
        assert any(check.search(text) for text in model.system_texts())

    def test_model_is_not_asked_to_record_session_summaries(self, planner_fakes: PlannerFakes) -> None:
        """memory_writer owns the summary, so a planner write would only waste a step."""
        model = scripted(final_message(FINAL_TEXT))

        run(planner_fakes, model)

        record_tool = next(
            tool for tool in model.bound_tools() if getattr(tool, "name", None) == RECORD_OUTCOME
        )
        for text in (*model.system_texts(), str(getattr(record_tool, "description"))):
            assert "summar" not in text.lower()

    def test_rejected_check_still_completes_with_the_lesson(self, planner_fakes: PlannerFakes) -> None:
        model = scripted(
            teach("call-teach"),
            quiz("call-check", COMPREHENSION_CHECK_SIZE),
            final_message(FINAL_TEXT),
        )

        state = run(planner_fakes, model, critic=reject_all_critic)

        assert state[HALT_REASON] == HaltReason.FINAL_MESSAGE
        assert state[REPLY] == FINAL_TEXT
        assert state[LESSON] is not None
        assert state[LESSON].context_chunks
        assert state[QUIZ_QUESTIONS] == []
        assert model.tool_output("call-check")
        assert planner_fakes.question_store.saved_questions == []


class TestGenerateQuiz:
    """A generated quiz's questions are kept in state, but the model never sees which option is correct."""

    @pytest.fixture()
    def model(self) -> FakePlannerModel:
        return scripted(quiz("call-quiz", QUIZ_SIZE), final_message(FINAL_TEXT))

    def test_state_keeps_the_requested_questions(
        self, planner_fakes: PlannerFakes, model: FakePlannerModel
    ) -> None:
        state = run(planner_fakes, model)

        questions = state[QUIZ_QUESTIONS]
        assert len(questions) == QUIZ_SIZE
        assert {q.theme for q in questions} == {DEFAULT_THEME}

    def test_state_keeps_the_quizzes_grounding_record(
        self, planner_fakes: PlannerFakes, model: FakePlannerModel
    ) -> None:
        state = run(planner_fakes, model)

        grounding = state[QUIZ_GROUNDING]
        assert isinstance(grounding, QuizGrounding)
        assert [entry.question_id for entry in grounding.questions] == [
            q.question_id for q in state[QUIZ_QUESTIONS]
        ]

    def test_tool_output_hides_the_correct_answer(
        self, planner_fakes: PlannerFakes, model: FakePlannerModel
    ) -> None:
        run(planner_fakes, model)

        output = model.tool_output("call-quiz")
        assert output
        assert ANSWER_FIELD.search(output) is None, output

    def test_tool_output_hides_the_explanations(
        self, planner_fakes: PlannerFakes, model: FakePlannerModel
    ) -> None:
        """An explanation says why an option is right, so it would reveal the answer."""
        state = run(planner_fakes, model)

        output = model.tool_output("call-quiz")
        for question in state[QUIZ_QUESTIONS]:
            assert question.text in output
            assert explanation_for(question.text) not in output


class TestQuizSizeBound:
    """A quiz size outside 1..MAX_QUIZ_QUESTIONS is refused before any generation cost."""

    @pytest.mark.parametrize("n", [0, MAX_QUIZ_QUESTIONS + 1])
    def test_out_of_range_size_is_reported_without_generating(
        self, planner_fakes: PlannerFakes, n: int
    ) -> None:
        model = scripted(quiz("call-quiz", n), final_message(FINAL_TEXT))

        state = run(planner_fakes, model)

        assert state[HALT_REASON] == HaltReason.FINAL_MESSAGE
        assert state[QUIZ_QUESTIONS] == []
        assert model.tool_output("call-quiz")
        assert planner_fakes.content_model.invocation_count == 0
