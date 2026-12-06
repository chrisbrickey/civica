"""Unit tests for civica.memory.checkpointer's state serializer."""

from civica.assessment.grounding import QuestionSimilarity, QuizGrounding
from civica.domain.source_ref import SourceRef
from civica.graph.planner import PreviousExchange
from civica.memory.checkpointer import state_serializer

_GROUNDING = QuizGrounding(
    chunks_retrieved=42,
    max_chunks=80,
    minimum_similarity=0.25,
    questions=(
        QuestionSimilarity(question_id="sample-question-id-001", highest=0.75, lowest=0.5, chunks=2),
        QuestionSimilarity(question_id="sample-question-id-002", highest=0.5, lowest=0.5),
    ),
)


def test_quiz_grounding_survives_a_round_trip_through_the_state_serializer() -> None:
    serializer = state_serializer()

    assert serializer.loads_typed(serializer.dumps_typed(_GROUNDING)) == _GROUNDING


_LEARNER_MESSAGE = "sample-learner-message"
_REPLY = "sample-reply"
_STEMS = ("sample-stem",)
_QUIZ_SOURCE = SourceRef(page_slug="sample-page", section_id="section-001")


def test_previous_exchange_keeps_its_quiz_sources_through_the_state_serializer() -> None:
    exchange = PreviousExchange(_LEARNER_MESSAGE, _REPLY, None, _STEMS, quiz_sources=(_QUIZ_SOURCE,))
    serializer = state_serializer()

    restored = serializer.loads_typed(serializer.dumps_typed(exchange))

    assert restored == exchange
    assert restored.quiz_sources == (_QUIZ_SOURCE,)


def test_a_previous_exchange_saved_before_quiz_sources_existed_has_none() -> None:
    exchange = PreviousExchange(_LEARNER_MESSAGE, _REPLY, None, _STEMS)

    assert exchange.quiz_sources == ()
