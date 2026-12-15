"""Unit tests for the planner's write, grounding, and learner message guards."""

import pytest

from civica.domain.themes import HISTOIRE_GEOGRAPHIE_ET_CULTURE
from civica.graph.planner import HaltReason
from civica.graph.trace import RetrievalGap
from civica.memory.records import MistakeEpisode, TopicMastery
from civica.memory.writer import get, list_records, put
from tests.support.assessment import reject_all_critic
from tests.support.memory import FULL_MASTERY
from tests.support.planner import (
    DEFAULT_THEME,
    MISTAKE,
    RECORD_OUTCOME,
    RETRIEVE_CORPUS,
    SAMPLE_KEY,
    SAMPLE_QUESTION_ID,
    SUGGEST_THEME,
    FakePlannerModel,
    PlannerFakes,
    final_message,
    tool_call,
)
from tests.support.planner_graph import (
    FINAL_TEXT,
    FOCUS,
    FORBIDDEN_WRITES,
    HALT_REASON,
    LEARNER_MESSAGE,
    LESSON,
    QUERY,
    QUIZ_QUESTIONS,
    QUIZ_SIZE,
    REPLY,
    SECOND_FINAL_TEXT,
    SECOND_LEARNER_MESSAGE,
    SUGGESTED_THEME,
    TOPIC_MASTERY_ARGS,
    assert_fallback_reply,
    compile_graph,
    empty_retrieval,
    favor_suggested_theme,
    invoke,
    quiz,
    repeat_forever,
    run,
    scripted,
    teach,
)
from tests.support.users import USER_ID


MULTI_QUERY_THEME = HISTOIRE_GEOGRAPHIE_ET_CULTURE

MISTAKE_VALUE: dict[str, object] = {
    "theme": DEFAULT_THEME.slug,
    "question_id": SAMPLE_QUESTION_ID,
    "sources": [],
}


class TestRecordOutcomeGuard:
    """Writes outside the planner allowlist never reach the store; the turn ends in a fallback lesson."""

    @pytest.mark.parametrize("kind", list(FORBIDDEN_WRITES))
    def test_forbidden_kind_halts_with_a_fallback_and_store_is_unchanged(
        self, planner_fakes: PlannerFakes, kind: str
    ) -> None:
        model = scripted(
            tool_call(RECORD_OUTCOME, "call-record", kind=kind, key=SAMPLE_KEY, value=FORBIDDEN_WRITES[kind]),
            final_message(FINAL_TEXT),
        )

        state = run(planner_fakes, model)

        assert state[HALT_REASON] == HaltReason.FORBIDDEN_WRITE
        assert_fallback_reply(state)
        assert model.invocation_count == 1
        assert planner_fakes.store.list_namespaces() == []

    def test_topic_mastery_is_refused_to_the_planner_but_allowed_in_process(
        self, planner_fakes: PlannerFakes
    ) -> None:
        model = scripted(tool_call(RECORD_OUTCOME, "call-record", **TOPIC_MASTERY_ARGS), final_message(FINAL_TEXT))
        mastery = TopicMastery(theme=DEFAULT_THEME, mastery=FULL_MASTERY)

        state = run(planner_fakes, model)
        refused = get(USER_ID, DEFAULT_THEME.slug, TopicMastery, planner_fakes.store)
        put(USER_ID, DEFAULT_THEME.slug, mastery, planner_fakes.store)

        assert state[HALT_REASON] == HaltReason.FORBIDDEN_WRITE
        assert refused is None
        assert get(USER_ID, DEFAULT_THEME.slug, TopicMastery, planner_fakes.store) == mastery

    def test_mistake_episode_is_written_for_the_context_user(self, planner_fakes: PlannerFakes) -> None:
        model = scripted(
            tool_call(RECORD_OUTCOME, "call-record", kind="mistake_episode", key=SAMPLE_KEY, value=MISTAKE_VALUE),
            final_message(FINAL_TEXT),
        )

        state = run(planner_fakes, model)

        assert state[HALT_REASON] == HaltReason.FINAL_MESSAGE
        assert list_records(USER_ID, MistakeEpisode, planner_fakes.store) == [MISTAKE]


class TestGroundingGuard:
    """With no retrieved passages, teach and generate_quiz short-circuit without the content model."""

    def test_teach_returns_insufficient_material_lesson(self, planner_fakes: PlannerFakes) -> None:
        fakes = empty_retrieval(planner_fakes)
        model = scripted(teach("call-teach"), final_message(FINAL_TEXT))

        state = run(fakes, model)

        assert state[LESSON] is not None
        assert state[LESSON].context_chunks == ()
        assert fakes.content_model.invocation_count == 0

    def test_generate_quiz_does_not_fail_the_turn(self, planner_fakes: PlannerFakes) -> None:
        fakes = empty_retrieval(planner_fakes)
        model = scripted(quiz("call-quiz", QUIZ_SIZE), final_message(FINAL_TEXT))

        state = run(fakes, model)

        assert state[HALT_REASON] == HaltReason.FINAL_MESSAGE
        assert state[REPLY] == FINAL_TEXT
        assert state[QUIZ_QUESTIONS] == []
        assert model.tool_output("call-quiz")
        assert fakes.content_model.invocation_count == 0
        assert fakes.question_store.saved_questions == []


class TestLearnerMessageBoundary:
    """The untrusted learner message goes in the human turn, never the system prompt."""

    @pytest.fixture()
    def model(self) -> FakePlannerModel:
        return scripted(tool_call(SUGGEST_THEME, "call-suggest"), final_message(FINAL_TEXT))

    def test_absent_from_every_system_message(
        self, planner_fakes: PlannerFakes, model: FakePlannerModel
    ) -> None:
        run(planner_fakes, model)

        assert model.system_texts()
        assert all(LEARNER_MESSAGE not in text for text in model.system_texts())

    def test_present_in_a_human_message(
        self, planner_fakes: PlannerFakes, model: FakePlannerModel
    ) -> None:
        run(planner_fakes, model)

        assert any(LEARNER_MESSAGE in text for text in model.human_texts())

    def test_previous_message_stays_out_of_system_messages(self, planner_fakes: PlannerFakes) -> None:
        model = scripted(final_message(FINAL_TEXT), final_message(SECOND_FINAL_TEXT))
        graph = compile_graph(planner_fakes, model)

        invoke(graph)
        invoke(graph, learner_message=SECOND_LEARNER_MESSAGE)

        assert LEARNER_MESSAGE in model.human_text(1)
        assert all(LEARNER_MESSAGE not in text for text in model.system_texts())


class TestRetrievalGaps:
    """Empty retrieval records a gap with the theme and query that failed; anything else records none."""

    def test_empty_teach_records_the_focus(self, planner_fakes: PlannerFakes) -> None:
        fakes = empty_retrieval(planner_fakes)

        run(fakes, scripted(teach("call-teach"), final_message(FINAL_TEXT)))

        assert fakes.trace.gaps == [RetrievalGap(theme=DEFAULT_THEME, query=FOCUS)]

    def test_empty_fallback_lesson_records_the_theme_name(self, planner_fakes: PlannerFakes) -> None:
        fakes = empty_retrieval(planner_fakes)
        favor_suggested_theme(fakes.store)

        run(fakes, repeat_forever())

        assert fakes.trace.gaps == [
            RetrievalGap(theme=SUGGESTED_THEME, query=SUGGESTED_THEME.display_name_fr)
        ]

    def test_empty_retrieve_corpus_records_the_query(self, planner_fakes: PlannerFakes) -> None:
        fakes = empty_retrieval(planner_fakes)
        model = scripted(
            tool_call(RETRIEVE_CORPUS, "call-retrieve", theme=DEFAULT_THEME.slug, query=QUERY),
            final_message(FINAL_TEXT),
        )

        run(fakes, model)

        assert fakes.trace.gaps == [RetrievalGap(theme=DEFAULT_THEME, query=QUERY)]

    def test_empty_quiz_records_the_theme_query(self, planner_fakes: PlannerFakes) -> None:
        fakes = empty_retrieval(planner_fakes)

        run(fakes, scripted(quiz("call-quiz", QUIZ_SIZE), final_message(FINAL_TEXT)))

        assert fakes.trace.gaps == [RetrievalGap(theme=DEFAULT_THEME, query=DEFAULT_THEME.display_name_fr)]

    def test_empty_histoire_quiz_records_each_sub_topic_query(self, planner_fakes: PlannerFakes) -> None:
        fakes = empty_retrieval(planner_fakes)
        model = scripted(
            quiz("call-quiz", QUIZ_SIZE, theme_slug=MULTI_QUERY_THEME.slug), final_message(FINAL_TEXT)
        )

        run(fakes, model)

        tried = [query for query, _ in fakes.retriever.calls]
        assert len(tried) > 1
        assert fakes.trace.gaps == [RetrievalGap(theme=MULTI_QUERY_THEME, query=query) for query in tried]

    def test_successful_teach_records_no_gap(self, planner_fakes: PlannerFakes) -> None:
        run(planner_fakes, scripted(teach("call-teach"), final_message(FINAL_TEXT)))

        assert planner_fakes.trace.gaps == []

    def test_critic_rejection_records_no_gap(self, planner_fakes: PlannerFakes) -> None:
        model = scripted(quiz("call-quiz", QUIZ_SIZE), final_message(FINAL_TEXT))

        state = run(planner_fakes, model, critic=reject_all_critic)

        assert state[QUIZ_QUESTIONS] == []
        assert planner_fakes.trace.gaps == []
