"""Unit tests for the Teach me fixed path."""

from collections.abc import Sequence
from dataclasses import replace

from civica.domain.chunk import Chunk
from civica.domain.source_ref import SourceRef
from civica.explanation.engine import RETRIEVAL_K, Explanation
from civica.graph.graph import TEACH_ME_CHECK, TEACH_ME_LESSON, TEACH_ME_PICK, InputKind
from civica.graph.planner import HaltReason
from civica.graph.trace import RetrievalGap
from civica.reflection.displayed import DisplayKind
from tests.support.assessment import FakeRetriever, grouped_generation_reply
from tests.support.fixed_path import (
    CHECK_STEM,
    TEACH_ME_TEXT,
    assert_fixed_trace,
    assert_short_reply_only,
    coach_turn,
    expected_picks,
    fixed_fakes,
    fixed_graph,
    lesson_or_check,
    no_planner,
    press,
)
from tests.support.planner import FakeSectionReader, PlannerFakes, RendezvousModel, final_message
from tests.support.planner_graph import FINAL_TEXT, LESSON_TEXT, SUGGESTED_THEME, scripted
from tests.support.users import USER_ID

COACH_THREAD_ID = f"{USER_ID}:coach"
OVERSIZED_SECTION_CHUNKS = RETRIEVAL_K + 2


def sections(chunks: Sequence[Chunk]) -> set[SourceRef]:
    return {SourceRef(page_slug=c.page_slug, section_id=c.section_id) for c in chunks}


def lesson_chunks(lesson: Explanation) -> list[Chunk]:
    return [content.chunk for content in lesson.context_chunks]


def section_texts(fakes: PlannerFakes) -> dict[SourceRef, list[str]]:
    """Each fake corpus section's chunk texts, as the section reader returns them."""
    read = fakes.section_reader(fakes.corpus.content_source_refs(SUGGESTED_THEME))
    return {ref: [chunk.text for chunk in chunks] for ref, chunks in read.items()}


class TestTeachMe:
    """The Teach me button runs a fixed path: one picked section, a lesson and its check, and no planner."""

    def test_makes_no_planner_call_and_two_content_calls(self, planner_fakes: PlannerFakes) -> None:
        fakes = fixed_fakes(planner_fakes, lesson_or_check())
        planner = no_planner()

        press(fixed_graph(fakes, planner), InputKind.TEACH_ME)

        assert planner.invocation_count == 0
        assert fakes.content_model.invocation_count == 2

    def test_sets_the_lesson_the_one_question_check_the_reply_and_the_halt_reason(
        self, planner_fakes: PlannerFakes
    ) -> None:
        fakes = fixed_fakes(planner_fakes, lesson_or_check())

        state = press(fixed_graph(fakes), InputKind.TEACH_ME)

        assert state["lesson"].text == LESSON_TEXT
        assert [question.text for question in state["quiz_questions"]] == [CHECK_STEM]
        assert state["reply"]
        assert state["halt_reason"] == HaltReason.FIXED_PATH

    def test_lesson_passages_are_the_first_picked_sections_chunks_not_a_search(
        self, planner_fakes: PlannerFakes
    ) -> None:
        fakes = fixed_fakes(planner_fakes, lesson_or_check(), chunks_per_section=2)
        (section,) = expected_picks(fakes, 1)

        state = press(fixed_graph(fakes), InputKind.TEACH_ME)

        assert lesson_chunks(state["lesson"]) == fakes.section_reader([section])[section]
        assert fakes.retriever.calls == []

    def test_lesson_read_from_a_picked_section_is_marked_unscored(self, planner_fakes: PlannerFakes) -> None:
        """Nothing was searched, so the lesson carries no similarity scores to report."""
        fakes = fixed_fakes(planner_fakes, lesson_or_check())

        state = press(fixed_graph(fakes), InputKind.TEACH_ME)

        assert state["lesson"].scored is False

    def test_lesson_passages_are_capped_at_the_retrieval_limit(self, planner_fakes: PlannerFakes) -> None:
        fakes = fixed_fakes(planner_fakes, lesson_or_check(), chunks_per_section=OVERSIZED_SECTION_CHUNKS)
        (section,) = expected_picks(fakes, 1)

        state = press(fixed_graph(fakes), InputKind.TEACH_ME)

        assert lesson_chunks(state["lesson"]) == fakes.section_reader([section])[section][:RETRIEVAL_K]

    def test_lesson_is_on_the_suggested_theme(self, planner_fakes: PlannerFakes) -> None:
        fakes = fixed_fakes(planner_fakes, lesson_or_check())

        state = press(fixed_graph(fakes), InputKind.TEACH_ME)

        assert {chunk.theme for chunk in lesson_chunks(state["lesson"])} == {SUGGESTED_THEME}
        assert {question.theme for question in state["quiz_questions"]} == {SUGGESTED_THEME}

    def test_check_cites_a_section_the_lesson_cited(self, planner_fakes: PlannerFakes) -> None:
        fakes = fixed_fakes(planner_fakes, lesson_or_check())

        state = press(fixed_graph(fakes), InputKind.TEACH_ME)

        (check,) = state["quiz_questions"]
        assert set(check.sources) <= sections(lesson_chunks(state["lesson"]))

    def test_check_is_written_from_exactly_the_lessons_passages(self, planner_fakes: PlannerFakes) -> None:
        model = lesson_or_check()
        fakes = fixed_fakes(planner_fakes, model, chunks_per_section=2)

        state = press(fixed_graph(fakes), InputKind.TEACH_ME)

        (check_prompt,) = model.quiz_prompts()
        lesson_texts = {chunk.text for chunk in lesson_chunks(state["lesson"])}
        assert lesson_texts
        for texts in section_texts(fakes).values():
            for text in texts:
                assert (text in check_prompt) == (text in lesson_texts), text

    def test_lesson_and_check_run_at_the_same_time(self, planner_fakes: PlannerFakes) -> None:
        """Each content call waits for the other, so the turn completes only if both are in flight together."""
        model = RendezvousModel(lesson=LESSON_TEXT, quiz_reply=grouped_generation_reply((1, CHECK_STEM)))
        fakes = fixed_fakes(planner_fakes, model)

        state = press(fixed_graph(fakes), InputKind.TEACH_ME)

        assert state["lesson"].text == LESSON_TEXT
        assert [question.text for question in state["quiz_questions"]] == [CHECK_STEM]

    def test_records_the_lesson_section_and_the_checks_sources_as_displayed(
        self, planner_fakes: PlannerFakes
    ) -> None:
        fakes = fixed_fakes(planner_fakes, lesson_or_check())

        state = press(fixed_graph(fakes), InputKind.TEACH_ME)

        (check,) = state["quiz_questions"]
        shown = sorted(((row.kind, row.question_id, row.source) for row in fakes.displayed_writer.rows), key=str)
        lesson_rows = [(DisplayKind.LESSON, None, ref) for ref in sections(lesson_chunks(state["lesson"]))]
        check_rows = [(DisplayKind.QUESTION, check.question_id, ref) for ref in check.sources]
        assert shown == sorted([*lesson_rows, *check_rows], key=str)
        assert {(row.user_id, row.thread_id) for row in fakes.displayed_writer.rows} == {(USER_ID, COACH_THREAD_ID)}

    def test_two_turns_in_a_row_teach_different_sections(self, planner_fakes: PlannerFakes) -> None:
        fakes = fixed_fakes(planner_fakes, lesson_or_check())
        graph = fixed_graph(fakes)

        first = press(graph, InputKind.TEACH_ME)
        second = press(graph, InputKind.TEACH_ME)

        first_sections = sections(lesson_chunks(first["lesson"]))
        second_sections = sections(lesson_chunks(second["lesson"]))
        assert first_sections and second_sections
        assert not first_sections & second_sections

    def test_trace_rows_name_each_fixed_step_then_end_in_fixed_path(self, planner_fakes: PlannerFakes) -> None:
        fakes = fixed_fakes(planner_fakes, lesson_or_check())

        press(fixed_graph(fakes), InputKind.TEACH_ME)

        assert_fixed_trace(
            fakes,
            [
                (0, TEACH_ME_PICK, None),
                (1, TEACH_ME_LESSON, None),
                (2, TEACH_ME_CHECK, None),
                (3, None, HaltReason.FIXED_PATH),
            ],
        )

    def test_tools_called_lists_the_fixed_steps(self, planner_fakes: PlannerFakes) -> None:
        fakes = fixed_fakes(planner_fakes, lesson_or_check())

        state = press(fixed_graph(fakes), InputKind.TEACH_ME)

        assert [call.name for call in state["tool_calls"]] == [TEACH_ME_PICK, TEACH_ME_LESSON, TEACH_ME_CHECK]

    def test_a_picked_section_with_no_chunks_records_a_gap_and_ends_with_a_short_reply(
        self, planner_fakes: PlannerFakes
    ) -> None:
        fakes = fixed_fakes(planner_fakes, lesson_or_check())
        (section,) = expected_picks(fakes, 1)
        fakes = replace(fakes, section_reader=FakeSectionReader(FakeRetriever(section_count=0), SUGGESTED_THEME))

        state = press(fixed_graph(fakes), InputKind.TEACH_ME)

        assert_short_reply_only(state)
        assert fakes.content_model.invocation_count == 0
        assert fakes.trace.gaps == [
            RetrievalGap(theme=SUGGESTED_THEME, query=f"{section.page_slug}/{section.section_id}")
        ]
        assert_fixed_trace(fakes, [(0, TEACH_ME_PICK, None), (1, None, HaltReason.FIXED_PATH)])

    def test_no_picked_section_records_a_gap_for_the_theme_and_ends_with_a_short_reply(
        self, planner_fakes: PlannerFakes
    ) -> None:
        """The default fake report has no sections, so the picker returns none."""
        fakes = replace(fixed_fakes(planner_fakes, lesson_or_check()), display_gaps=planner_fakes.display_gaps)

        state = press(fixed_graph(fakes), InputKind.TEACH_ME)

        assert_short_reply_only(state)
        assert fakes.content_model.invocation_count == 0
        assert fakes.trace.gaps == [RetrievalGap(theme=SUGGESTED_THEME, query=SUGGESTED_THEME.display_name_fr)]

    def test_a_failed_lesson_drops_the_check_and_ends_with_a_short_reply(self, planner_fakes: PlannerFakes) -> None:
        fakes = fixed_fakes(planner_fakes, lesson_or_check(fail_lessons=True))

        state = press(fixed_graph(fakes), InputKind.TEACH_ME)

        assert_short_reply_only(state)
        assert fakes.displayed_writer.rows == []

    def test_a_failed_check_still_shows_the_lesson(self, planner_fakes: PlannerFakes) -> None:
        fakes = fixed_fakes(planner_fakes, lesson_or_check(fail_quizzes=True))

        state = press(fixed_graph(fakes), InputKind.TEACH_ME)

        assert state["lesson"].text == LESSON_TEXT
        assert state["quiz_questions"] == []
        assert state["halt_reason"] == HaltReason.FIXED_PATH

    def test_teach_me_typed_as_a_message_still_goes_to_the_planner(self, planner_fakes: PlannerFakes) -> None:
        fakes = fixed_fakes(planner_fakes, lesson_or_check())
        planner = scripted(final_message(FINAL_TEXT))

        state = coach_turn(fixed_graph(fakes, planner), InputKind.MESSAGE, TEACH_ME_TEXT)

        assert planner.invocation_count == 1
        assert state["reply"] == FINAL_TEXT
        assert state["halt_reason"] == HaltReason.FINAL_MESSAGE
