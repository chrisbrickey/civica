"""Unit tests for section-aware planner quizzes and the rows each turn records as shown."""

import logging
import random
import uuid
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace

import pytest
from langchain_core.messages import AIMessage

from civica.assessment.grounding import QuizGrounding
from civica.domain.question import Question
from civica.domain.source_ref import SourceRef
from civica.explanation.engine import Explanation
from civica.graph.planner import HaltReason
from civica.reflection.displayed import DisplayKind, DisplayedRow
from civica.reflection.section_picker import pick_sections
from tests.support.assessment import (
    SAMPLE_OPTIONS,
    FakeChatModel,
    FakeRetriever,
    grouped_generation_reply,
    make_question,
    reject_all_critic,
)
from tests.support.planner import (
    DEFAULT_THEME,
    PICKER_SEED,
    FakeSectionReader,
    PlannerFakes,
    final_message,
    with_section_picking,
)
from tests.support.planner_graph import (
    COMPREHENSION_CHECK_SIZE,
    FINAL_TEXT,
    FOCUS,
    HALT_REASON,
    LEARNER_MESSAGE,
    LESSON,
    LESSON_TEXT,
    NODES_LOGGER,
    QUIZ_GROUNDING,
    QUIZ_QUESTIONS,
    QUIZ_SIZE,
    REPLY,
    SECOND_FINAL_TEXT,
    SECOND_LEARNER_MESSAGE,
    THREAD_ID,
    PlannerGraph,
    assert_fallback_reply,
    compile_graph,
    empty_retrieval,
    invoke,
    quiz,
    repeat_forever,
    run,
    scripted,
    teach,
)
from tests.support.users import USER_ID


# The fake corpus a picker chooses from is larger than what teach retrieves, so the two are told apart.
CORPUS_SECTION_COUNT = 5
SMALL_CORPUS_SECTION_COUNT = 3
LARGER_THAN_CORPUS_QUIZ = 5
CHUNKS_PER_LESSON_SECTION = 2
SAMPLE_PROMPT_VERSION = "sample-prompt-version"

REPEATED_STEM = "sample-stem-shown-last-turn"
OTHER_SHOWN_STEM = "sample-stem-also-shown-last-turn"
NEW_STEM = "sample-stem-never-shown"

# A displayed row reduced to what the learner was shown: (kind, question_id, section).
ShownRow = tuple[DisplayKind, str | None, SourceRef]


def _picking(fakes: PlannerFakes, section_count: int = CORPUS_SECTION_COUNT) -> PlannerFakes:
    """Fakes whose quizzes pick from a fake corpus of `section_count` sections."""
    return with_section_picking(fakes, FakeRetriever(section_count=section_count))


def _corpus_refs(fakes: PlannerFakes) -> list[SourceRef]:
    return fakes.corpus.content_source_refs(DEFAULT_THEME)


def _section_texts(fakes: PlannerFakes) -> dict[SourceRef, list[str]]:
    """Each corpus section's chunk texts on the default theme."""
    texts: dict[SourceRef, list[str]] = {}
    for content in fakes.corpus.chunks(DEFAULT_THEME):
        ref = SourceRef(page_slug=content.chunk.page_slug, section_id=content.chunk.section_id)
        texts.setdefault(ref, []).append(content.chunk.text)
    return texts


def _lesson_sections(lesson: Explanation) -> set[SourceRef]:
    return {
        SourceRef(page_slug=c.chunk.page_slug, section_id=c.chunk.section_id) for c in lesson.context_chunks
    }


def _cited(questions: Sequence[Question]) -> list[SourceRef]:
    return [source for question in questions for source in question.sources]


def _shown(rows: Sequence[DisplayedRow]) -> Counter[ShownRow]:
    return Counter((row.kind, row.question_id, row.source) for row in rows)


def _question_rows(questions: Sequence[Question]) -> Counter[ShownRow]:
    return Counter((DisplayKind.QUESTION, q.question_id, source) for q in questions for source in q.sources)


def _lesson_rows(lesson: Explanation) -> Counter[ShownRow]:
    return Counter((DisplayKind.LESSON, None, source) for source in _lesson_sections(lesson))


def _mark_displayed(fakes: PlannerFakes, sources: Sequence[SourceRef]) -> None:
    """Record `sources` as already shown to USER_ID in an earlier turn."""
    fakes.displayed_writer.record([
        DisplayedRow(
            user_id=USER_ID, thread_id=THREAD_ID, turn_id=uuid.uuid4(),
            kind=DisplayKind.LESSON, question_id=None, source=source,
        )
        for source in sources
    ])


def _answered(fakes: PlannerFakes, source: SourceRef, is_correct: bool) -> None:
    """A saved question citing `source`, answered right or wrong by USER_ID."""
    question = make_question(text=f"sample-answered-{source.section_id}", sources=(source,))
    fakes.question_store.save([question], SAMPLE_PROMPT_VERSION)
    chosen = question.correct_index if is_correct else (question.correct_index + 1) % len(SAMPLE_OPTIONS)
    fakes.answer_logger(USER_ID, DEFAULT_THEME, question.question_id, chosen, question.correct_index, is_correct)


def _lesson_then_check(call_suffix: str = "") -> tuple[AIMessage, ...]:
    return (
        teach(f"call-teach{call_suffix}"),
        quiz(f"call-check{call_suffix}", COMPREHENSION_CHECK_SIZE),
        final_message(FINAL_TEXT),
    )


def _quiz_turn(call_id: str, n: int = QUIZ_SIZE) -> tuple[AIMessage, ...]:
    return (quiz(call_id, n), final_message(FINAL_TEXT))


class TestPickedQuiz:
    """A quiz with no lesson draws each question from a different section chosen by the picker."""

    def test_each_question_cites_a_different_picked_section(self, planner_fakes: PlannerFakes) -> None:
        fakes = _picking(planner_fakes)
        report = fakes.display_gaps(USER_ID, DEFAULT_THEME)

        state = run(fakes, scripted(*_quiz_turn("call-quiz")))

        questions = state[QUIZ_QUESTIONS]
        expected = pick_sections(report, {}, QUIZ_SIZE, random.Random(PICKER_SEED))
        assert all(len(q.sources) == 1 for q in questions)
        assert sorted(_cited(questions), key=str) == sorted(expected, key=str)

    def test_each_question_is_written_from_its_sections_passages_only(self, planner_fakes: PlannerFakes) -> None:
        fakes = _picking(planner_fakes)

        state = run(fakes, scripted(*_quiz_turn("call-quiz")))

        prompt = fakes.content_model.human_text(0)
        cited = set(_cited(state[QUIZ_QUESTIONS]))
        for source, texts in _section_texts(fakes).items():
            for text in texts:
                assert (text in prompt) == (source in cited), source

    def test_makes_no_search_call(self, planner_fakes: PlannerFakes) -> None:
        fakes = _picking(planner_fakes)

        state = run(fakes, scripted(*_quiz_turn("call-quiz")))

        assert len(state[QUIZ_QUESTIONS]) == QUIZ_SIZE
        assert fakes.retriever.calls == []

    def test_carries_no_grounding_record(self, planner_fakes: PlannerFakes) -> None:
        fakes = _picking(planner_fakes)

        state = run(fakes, scripted(*_quiz_turn("call-quiz")))

        assert state[QUIZ_QUESTIONS]
        assert state[QUIZ_GROUNDING] is None

    def test_fewer_sections_than_requested_gives_a_shorter_quiz_without_reuse(
        self, planner_fakes: PlannerFakes
    ) -> None:
        fakes = _picking(planner_fakes, SMALL_CORPUS_SECTION_COUNT)

        state = run(fakes, scripted(*_quiz_turn("call-quiz", LARGER_THAN_CORPUS_QUIZ)))

        cited = _cited(state[QUIZ_QUESTIONS])
        assert len(state[QUIZ_QUESTIONS]) == SMALL_CORPUS_SECTION_COUNT
        assert sorted(cited, key=str) == sorted(_corpus_refs(fakes), key=str)

    def test_a_later_quiz_covers_the_sections_not_yet_shown(self, planner_fakes: PlannerFakes) -> None:
        fakes = _picking(planner_fakes, SMALL_CORPUS_SECTION_COUNT)
        graph = compile_graph(fakes, scripted(*_quiz_turn("call-quiz-1"), *_quiz_turn("call-quiz-2")))

        first = _cited(invoke(graph)[QUIZ_QUESTIONS])
        second = _cited(invoke(graph, learner_message=SECOND_LEARNER_MESSAGE)[QUIZ_QUESTIONS])

        (never_shown,) = set(_corpus_refs(fakes)) - set(first)
        assert never_shown in second

    def test_the_weakest_displayed_section_comes_back_first(self, planner_fakes: PlannerFakes) -> None:
        fakes = _picking(planner_fakes, SMALL_CORPUS_SECTION_COUNT)
        right_1, wrong, right_2 = _corpus_refs(fakes)
        _mark_displayed(fakes, [right_1, wrong, right_2])
        _answered(fakes, right_1, is_correct=True)
        _answered(fakes, wrong, is_correct=False)
        _answered(fakes, right_2, is_correct=True)

        state = run(fakes, scripted(*_quiz_turn("call-quiz", COMPREHENSION_CHECK_SIZE)))

        assert _cited(state[QUIZ_QUESTIONS]) == [wrong]

    def test_falls_back_to_search_when_the_picker_returns_nothing(self, planner_fakes: PlannerFakes) -> None:
        """The default fake report has no sections, so the picker returns none."""
        state = run(planner_fakes, scripted(*_quiz_turn("call-quiz")))

        assert len(state[QUIZ_QUESTIONS]) == QUIZ_SIZE
        assert planner_fakes.retriever.calls
        assert isinstance(state[QUIZ_GROUNDING], QuizGrounding)

    def test_falls_back_to_search_when_no_picked_section_has_chunks(self, planner_fakes: PlannerFakes) -> None:
        fakes = replace(
            _picking(planner_fakes), section_reader=FakeSectionReader(FakeRetriever(section_count=0))
        )

        state = run(fakes, scripted(*_quiz_turn("call-quiz")))

        assert len(state[QUIZ_QUESTIONS]) == QUIZ_SIZE
        assert fakes.retriever.calls


class TestComprehensionCheckSections:
    """A check after a lesson draws from the lesson's cited sections, never through the picker."""

    def test_check_cites_a_section_the_lesson_cited(self, planner_fakes: PlannerFakes) -> None:
        fakes = _picking(planner_fakes)

        state = run(fakes, scripted(*_lesson_then_check()))

        (question,) = state[QUIZ_QUESTIONS]
        assert set(question.sources) <= _lesson_sections(state[LESSON])

    def test_check_searches_nothing_beyond_the_lesson(self, planner_fakes: PlannerFakes) -> None:
        fakes = _picking(planner_fakes)

        run(fakes, scripted(*_lesson_then_check()))

        assert fakes.retriever.calls == [(FOCUS, DEFAULT_THEME)]

    def test_check_is_written_from_the_lessons_passages_only(self, planner_fakes: PlannerFakes) -> None:
        fakes = _picking(planner_fakes)

        state = run(fakes, scripted(*_lesson_then_check()))

        check_prompt = fakes.content_model.human_text(1)
        lesson_sections = _lesson_sections(state[LESSON])
        (cited,) = state[QUIZ_QUESTIONS][0].sources
        for source, texts in _section_texts(fakes).items():
            for text in texts:
                if source not in lesson_sections:
                    assert text not in check_prompt, source
        assert all(text in check_prompt for text in _section_texts(fakes)[cited])

    def test_guard_check_stays_on_the_lesson_even_when_its_sections_are_already_displayed(
        self, planner_fakes: PlannerFakes
    ) -> None:
        """Every lesson section is displayed and gaps remain elsewhere, so the picker would leave the lesson."""
        fakes = _picking(planner_fakes)
        _mark_displayed(fakes, planner_fakes.retriever.content_source_refs(DEFAULT_THEME))

        state = run(fakes, scripted(*_lesson_then_check()))

        (question,) = state[QUIZ_QUESTIONS]
        assert set(question.sources) <= _lesson_sections(state[LESSON])

    def test_an_ungrounded_lesson_counts_as_no_lesson(self, planner_fakes: PlannerFakes) -> None:
        """Search finds nothing here, so a check can only come from the picker."""
        fakes = replace(_picking(planner_fakes), retriever=FakeRetriever(section_count=0))

        state = run(fakes, scripted(*_lesson_then_check()))

        assert state[LESSON].context_chunks == ()
        (question,) = state[QUIZ_QUESTIONS]
        assert set(question.sources) <= set(_corpus_refs(fakes))

    def test_two_lessons_in_a_row_get_checks_on_different_sections(self, planner_fakes: PlannerFakes) -> None:
        fakes = _picking(planner_fakes)
        graph = compile_graph(fakes, scripted(*_lesson_then_check("-1"), *_lesson_then_check("-2")))

        first = invoke(graph)
        second = invoke(graph, learner_message=SECOND_LEARNER_MESSAGE)

        (first_check,) = first[QUIZ_QUESTIONS]
        (second_check,) = second[QUIZ_QUESTIONS]
        assert set(second_check.sources) <= _lesson_sections(second[LESSON])
        assert not set(second_check.sources) & set(first_check.sources)
        assert second_check.text != first_check.text

    def test_a_lesson_whose_only_section_was_just_quizzed_still_gets_a_check_from_it(
        self, planner_fakes: PlannerFakes
    ) -> None:
        fakes = replace(_picking(planner_fakes), retriever=FakeRetriever(section_count=1))
        graph = compile_graph(fakes, scripted(*_lesson_then_check("-1"), *_lesson_then_check("-2")))

        invoke(graph)
        second = invoke(graph, learner_message=SECOND_LEARNER_MESSAGE)

        (check,) = second[QUIZ_QUESTIONS]
        assert set(check.sources) == _lesson_sections(second[LESSON])


def _two_quiz_turns(fakes: PlannerFakes, *turn_replies: str) -> tuple[PlannerFakes, PlannerGraph]:
    """Picking fakes whose content model writes `turn_replies` in order, and a graph for two quiz turns."""
    fakes = replace(_picking(fakes), content_model=FakeChatModel(replies=turn_replies))
    return fakes, compile_graph(fakes, scripted(*_quiz_turn("call-quiz-1"), *_quiz_turn("call-quiz-2")))


class TestRepeatsFromThePreviousExchange:
    """A question whose stem was shown in the previous exchange is dropped, not shown again."""

    def test_a_repeated_question_is_dropped_and_the_quiz_comes_back_shorter(
        self, planner_fakes: PlannerFakes
    ) -> None:
        _, graph = _two_quiz_turns(
            planner_fakes,
            grouped_generation_reply((1, REPEATED_STEM), (2, OTHER_SHOWN_STEM)),
            grouped_generation_reply((1, REPEATED_STEM), (2, NEW_STEM)),
        )

        invoke(graph)
        state = invoke(graph, learner_message=SECOND_LEARNER_MESSAGE)

        assert [q.text for q in state[QUIZ_QUESTIONS]] == [NEW_STEM]

    def test_a_dropped_repeat_writes_no_displayed_row(self, planner_fakes: PlannerFakes) -> None:
        fakes, graph = _two_quiz_turns(
            planner_fakes,
            grouped_generation_reply((1, REPEATED_STEM), (2, OTHER_SHOWN_STEM)),
            grouped_generation_reply((1, REPEATED_STEM), (2, NEW_STEM)),
        )
        first = invoke(graph)
        rows_before = len(fakes.displayed_writer.rows)

        second = invoke(graph, learner_message=SECOND_LEARNER_MESSAGE)

        assert len(first[QUIZ_QUESTIONS]) == QUIZ_SIZE
        assert _shown(fakes.displayed_writer.rows[rows_before:]) == _question_rows(second[QUIZ_QUESTIONS])

    def test_a_searched_quiz_drops_a_question_from_the_previous_exchange(
        self, planner_fakes: PlannerFakes
    ) -> None:
        """The default fake report has no sections, so both quizzes fall back to search."""
        fakes = replace(
            planner_fakes,
            content_model=FakeChatModel(
                replies=(
                    grouped_generation_reply((1, REPEATED_STEM), (2, OTHER_SHOWN_STEM)),
                    grouped_generation_reply((1, REPEATED_STEM), (2, NEW_STEM)),
                )
            ),
        )
        graph = compile_graph(fakes, scripted(*_quiz_turn("call-quiz-1"), *_quiz_turn("call-quiz-2")))

        invoke(graph)
        state = invoke(graph, learner_message=SECOND_LEARNER_MESSAGE)

        assert fakes.retriever.calls
        assert [q.text for q in state[QUIZ_QUESTIONS]] == [NEW_STEM]

    def test_every_question_repeated_reports_no_quiz_and_the_turn_completes(
        self, planner_fakes: PlannerFakes
    ) -> None:
        repeat = grouped_generation_reply((1, REPEATED_STEM), (2, OTHER_SHOWN_STEM))
        _, graph = _two_quiz_turns(planner_fakes, repeat, repeat)

        invoke(graph)
        state = invoke(graph, learner_message=SECOND_LEARNER_MESSAGE)

        assert state[QUIZ_QUESTIONS] == []
        assert state[HALT_REASON] == HaltReason.FINAL_MESSAGE
        assert state[REPLY] == FINAL_TEXT

    def test_a_second_lesson_never_repeats_the_check_just_shown(self, planner_fakes: PlannerFakes) -> None:
        fakes = replace(
            _picking(planner_fakes),
            retriever=FakeRetriever(section_count=1),
            content_model=FakeChatModel(
                replies=(
                    LESSON_TEXT,
                    grouped_generation_reply((1, REPEATED_STEM)),
                    LESSON_TEXT,
                    grouped_generation_reply((1, REPEATED_STEM)),
                )
            ),
        )
        graph = compile_graph(fakes, scripted(*_lesson_then_check("-1"), *_lesson_then_check("-2")))

        invoke(graph)
        second = invoke(graph, learner_message=SECOND_LEARNER_MESSAGE)

        assert second[LESSON].context_chunks
        assert second[QUIZ_QUESTIONS] == []


class TestDisplayedRows:
    """What reached the learner is recorded once per turn: lesson sections and each shown question's sources."""

    def test_a_grounded_lesson_writes_one_row_per_cited_section(self, planner_fakes: PlannerFakes) -> None:
        fakes = replace(planner_fakes, retriever=FakeRetriever(chunks_per_section=CHUNKS_PER_LESSON_SECTION))

        state = run(fakes, scripted(teach("call-teach"), final_message(FINAL_TEXT)))

        assert len(state[LESSON].context_chunks) > len(_lesson_sections(state[LESSON]))
        assert _shown(fakes.displayed_writer.rows) == _lesson_rows(state[LESSON])

    def test_rows_carry_the_learner_thread_and_turn(self, planner_fakes: PlannerFakes) -> None:
        run(planner_fakes, scripted(*_lesson_then_check()))

        rows = planner_fakes.displayed_writer.rows
        assert rows
        turn_ids = {step.turn_id for step in planner_fakes.trace.steps}
        assert {(row.user_id, row.thread_id, row.turn_id) for row in rows} == {
            (USER_ID, THREAD_ID, turn_id) for turn_id in turn_ids
        }

    def test_an_insufficient_material_lesson_writes_no_rows(self, planner_fakes: PlannerFakes) -> None:
        fakes = empty_retrieval(planner_fakes)

        run(fakes, scripted(teach("call-teach"), final_message(FINAL_TEXT)))

        assert fakes.displayed_writer.rows == []

    @pytest.mark.parametrize("picking", [False, True], ids=["searched", "picked"])
    def test_a_quiz_writes_one_row_per_source_of_each_question(
        self, planner_fakes: PlannerFakes, picking: bool
    ) -> None:
        fakes = _picking(planner_fakes) if picking else planner_fakes

        state = run(fakes, scripted(*_quiz_turn("call-quiz")))

        assert state[QUIZ_QUESTIONS]
        assert _shown(fakes.displayed_writer.rows) == _question_rows(state[QUIZ_QUESTIONS])

    def test_a_lesson_and_its_check_write_both(self, planner_fakes: PlannerFakes) -> None:
        state = run(planner_fakes, scripted(*_lesson_then_check()))

        assert state[QUIZ_QUESTIONS]
        assert _shown(planner_fakes.displayed_writer.rows) == (
            _lesson_rows(state[LESSON]) + _question_rows(state[QUIZ_QUESTIONS])
        )

    def test_questions_the_critic_drops_write_no_rows(self, planner_fakes: PlannerFakes) -> None:
        state = run(planner_fakes, scripted(*_quiz_turn("call-quiz")), critic=reject_all_critic)

        assert state[QUIZ_QUESTIONS] == []
        assert planner_fakes.displayed_writer.rows == []

    def test_a_fallback_lesson_writes_its_rows(self, planner_fakes: PlannerFakes) -> None:
        state = run(planner_fakes, repeat_forever())

        assert_fallback_reply(state)
        assert _shown(planner_fakes.displayed_writer.rows) == _lesson_rows(state[LESSON])

    def test_a_turn_that_shows_nothing_writes_nothing(self, planner_fakes: PlannerFakes) -> None:
        graph = compile_graph(
            planner_fakes,
            scripted(teach("call-teach"), final_message(FINAL_TEXT), final_message(SECOND_FINAL_TEXT)),
        )
        invoke(graph)
        rows_after_lesson = list(planner_fakes.displayed_writer.rows)

        invoke(graph, learner_message=SECOND_LEARNER_MESSAGE)

        assert rows_after_lesson
        assert planner_fakes.displayed_writer.rows == rows_after_lesson


PLANNER_LOGGER = "civica.graph.planner"
QUIZ_SECTIONS_EVENT = "quiz_sections"
DISPLAYED_EVENT = "displayed_recorded"


def _log_lines(caplog: pytest.LogCaptureFixture, logger: str, event: str) -> list[dict[str, str]]:
    """The key=value fields of each `event` line from `logger`, in order."""
    return [
        dict(field.split("=", 1) for field in record.getMessage().split()[1:])
        for record in caplog.records
        if record.name == logger and record.getMessage().split()[0] == event
    ]


def _quiz_line(caplog: pytest.LogCaptureFixture) -> dict[str, str]:
    (line,) = _log_lines(caplog, PLANNER_LOGGER, QUIZ_SECTIONS_EVENT)
    return line


class TestSectionLogLines:
    """Log lines let a developer see how each quiz chose its sections and what each turn recorded as shown."""

    def test_a_picked_quiz_logs_its_path_and_gap_count(
        self, planner_fakes: PlannerFakes, caplog: pytest.LogCaptureFixture
    ) -> None:
        fakes = _picking(planner_fakes)

        with caplog.at_level(logging.INFO):
            run(fakes, scripted(*_quiz_turn("call-quiz")))

        line = _quiz_line(caplog)
        assert line["user_id"] == str(USER_ID)
        assert line["turn_id"] == str(fakes.trace.steps[0].turn_id)
        assert (line["path"], line["sections"], line["questions"]) == ("picked", str(QUIZ_SIZE), str(QUIZ_SIZE))
        assert (line["picked_gaps"], line["picked_weakest"]) == (str(QUIZ_SIZE), "0")

    def test_a_quiz_from_weak_displayed_sections_logs_them_as_weakest(
        self, planner_fakes: PlannerFakes, caplog: pytest.LogCaptureFixture
    ) -> None:
        fakes = _picking(planner_fakes, SMALL_CORPUS_SECTION_COUNT)
        _mark_displayed(fakes, _corpus_refs(fakes))

        with caplog.at_level(logging.INFO):
            run(fakes, scripted(*_quiz_turn("call-quiz", COMPREHENSION_CHECK_SIZE)))

        line = _quiz_line(caplog)
        assert (line["path"], line["picked_gaps"], line["picked_weakest"]) == ("picked", "0", "1")

    def test_a_check_after_a_lesson_logs_the_lesson_path(
        self, planner_fakes: PlannerFakes, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO):
            run(_picking(planner_fakes), scripted(*_lesson_then_check()))

        line = _quiz_line(caplog)
        assert (line["path"], line["picked_gaps"], line["picked_weakest"]) == ("lesson", "0", "0")
        assert line["questions"] == str(COMPREHENSION_CHECK_SIZE)

    def test_a_searched_quiz_logs_the_search_path(
        self, planner_fakes: PlannerFakes, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO):
            run(planner_fakes, scripted(*_quiz_turn("call-quiz")))

        assert _quiz_line(caplog)["path"] == "search"

    def test_a_quiz_that_shows_nothing_logs_zero_questions(
        self, planner_fakes: PlannerFakes, caplog: pytest.LogCaptureFixture
    ) -> None:
        repeat = grouped_generation_reply((1, REPEATED_STEM), (2, OTHER_SHOWN_STEM))
        _, graph = _two_quiz_turns(planner_fakes, repeat, repeat)
        invoke(graph)

        with caplog.at_level(logging.INFO):
            invoke(graph, learner_message=SECOND_LEARNER_MESSAGE)

        line = _quiz_line(caplog)
        assert (line["sections"], line["questions"]) == ("0", "0")

    def test_each_turn_logs_how_many_lesson_and_question_rows_it_recorded(
        self, planner_fakes: PlannerFakes, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO):
            state = run(_picking(planner_fakes), scripted(*_lesson_then_check()))

        (line,) = _log_lines(caplog, NODES_LOGGER, DISPLAYED_EVENT)
        assert line["user_id"] == str(USER_ID)
        assert line["lessons"] == str(len(_lesson_sections(state[LESSON])))
        assert line["questions"] == str(sum(_question_rows(state[QUIZ_QUESTIONS]).values()))

    def test_a_turn_that_shows_nothing_logs_zero_rows(
        self, planner_fakes: PlannerFakes, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO):
            run(planner_fakes, scripted(final_message(FINAL_TEXT)))

        (line,) = _log_lines(caplog, NODES_LOGGER, DISPLAYED_EVENT)
        assert (line["lessons"], line["questions"]) == ("0", "0")

    def test_log_lines_carry_no_learner_text(
        self, planner_fakes: PlannerFakes, caplog: pytest.LogCaptureFixture
    ) -> None:
        with caplog.at_level(logging.INFO):
            run(_picking(planner_fakes), scripted(*_lesson_then_check()))

        messages = [record.getMessage() for record in caplog.records]
        assert all(LEARNER_MESSAGE not in message and LESSON_TEXT not in message for message in messages)
