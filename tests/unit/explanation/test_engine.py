"""Unit tests for civica.explanation.engine

No network calls. No DB spinup."""

import logging

import pytest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from civica.domain.chunk import Chunk
from civica.domain.themes import PRINCIPES_ET_VALEURS_DE_LA_REPUBLIQUE, Theme
from civica.explanation.engine import MINIMUM_SIMILARITY, Explanation, explain, explain_passages
from civica.explanation.prompts import WordLimits
from civica.retrieval.content import ContentChunk
from tests.support.llm import FakeChatModelBase

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_SAMPLE_THEME = PRINCIPES_ET_VALEURS_DE_LA_REPUBLIQUE
_SAMPLE_QUESTION = "What does sample-value mean in the Republic?"
_SAMPLE_RESPONSE_TEXT = "sample explanation text"

_SAMPLE_PASSAGE_ONE = "sample passage one about civic values."
_SAMPLE_PASSAGE_TWO = "sample passage two about civic duties."

_BELOW_FLOOR_SIMILARITY = MINIMUM_SIMILARITY - 0.1
_ABOVE_FLOOR_SIMILARITY = MINIMUM_SIMILARITY + 0.1

_ENGINE_LOGGER = "civica.explanation.engine"

_BELOW_FLOOR_PASSAGE = "sample passage below the similarity floor."
_ABOVE_FLOOR_PASSAGE = "sample passage above the similarity floor."
_BOUNDARY_PASSAGE = "sample passage exactly at the similarity floor."

# Hard product contracts. Pinned here as literal strings so that a passing assertion proves
# the implementation actually contains this text, rather reusing the same constant.
_GROUNDING_CONTRACT = "Use only the provided passages. Do not draw on outside knowledge."
_ENGLISH_CONTRACT = "Respond in English, retaining key French vocabulary"

_LESSON_WORD_RULE = "150 words"
_BRIEF_WORD_RULE = "80 words"

_INJECTED_WORD_LIMITS = WordLimits(lesson=42, brief=7)
_INJECTED_LESSON_RULE = "42 words"
_INJECTED_BRIEF_RULE = "7 words"

_INSUFFICIENT_MATERIAL_SUBSTRING = "insufficient official material"

# Providers return either a plain string or a list of typed blocks.
# When thinking is on, the text the learner should see is one block among several.
_BLOCK_STRUCTURED_CONTENT = [
    {"type": "thinking", "thinking": "sample internal reasoning"},
    {"type": "text", "text": _SAMPLE_RESPONSE_TEXT},
]

_TRUNCATED_METADATA = {"stop_reason": "max_tokens"}
_COMPLETE_METADATA = {"stop_reason": "end_turn"}


# ---------------------------------------------------------------------------
# Fakes (dependency injection, not monkeypatching)
# ---------------------------------------------------------------------------


def _make_content_chunk(text: str, page_slug: str, similarity: float = 0.9) -> ContentChunk:
    return ContentChunk(
        chunk=Chunk(
            theme=_SAMPLE_THEME,
            page_slug=page_slug,
            section_id="sample-section",
            chunk_index=0,
            content_hash="sample-hash",
            text=text,
        ),
        similarity=similarity,
    )


class _FakeRetriever:
    """Fake SearchFn: records the (query, theme) it was called with, returns a fixed result."""

    def __init__(self, result: list[ContentChunk]) -> None:
        self.result = result
        self.calls: list[tuple[str, Theme | None]] = []

    def __call__(self, query: str, theme: Theme | None) -> list[ContentChunk]:
        self.calls.append((query, theme))
        return self.result


class _FakeChatModel(FakeChatModelBase):
    """Fake chat model: returns one canned AIMessage for every call.

    Content and metadata are settable so tests can exercise block-structured and truncated responses.
    """

    canned_content: str | list[dict[str, str]] = _SAMPLE_RESPONSE_TEXT
    canned_metadata: dict[str, str] = {}

    def _reply_for(self, call_index: int) -> AIMessage:
        return AIMessage(content=self.canned_content, response_metadata=dict(self.canned_metadata))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _system_message(messages: list[BaseMessage]) -> SystemMessage:
    matches = [m for m in messages if isinstance(m, SystemMessage)]
    assert len(matches) == 1, "expected exactly one system message in the prompt"
    return matches[0]


def _human_message(messages: list[BaseMessage]) -> HumanMessage:
    matches = [m for m in messages if isinstance(m, HumanMessage)]
    assert len(matches) == 1, "expected exactly one human message in the prompt"
    return matches[0]


def _concatenated_text(messages: list[BaseMessage]) -> str:
    """Every message's content joined, for whole-prompt substring checks."""
    return "\n".join(str(message.content) for message in messages)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def sample_chunks() -> list[ContentChunk]:
    return [
        _make_content_chunk(_SAMPLE_PASSAGE_ONE, "sample-page-one"),
        _make_content_chunk(_SAMPLE_PASSAGE_TWO, "sample-page-two"),
    ]


@pytest.fixture()
def sample_passages(sample_chunks: list[ContentChunk]) -> list[Chunk]:
    """Plain chunks, as a section read returns them."""
    return [content.chunk for content in sample_chunks]


@pytest.fixture()
def retriever(sample_chunks: list[ContentChunk]) -> _FakeRetriever:
    return _FakeRetriever(sample_chunks)


@pytest.fixture()
def empty_retriever() -> _FakeRetriever:
    return _FakeRetriever([])


@pytest.fixture()
def chat_client() -> _FakeChatModel:
    return _FakeChatModel()


@pytest.fixture()
def below_floor_chunk() -> ContentChunk:
    return _make_content_chunk(
        _BELOW_FLOOR_PASSAGE, "sample-page-below-floor", similarity=_BELOW_FLOOR_SIMILARITY
    )


@pytest.fixture()
def above_floor_chunk() -> ContentChunk:
    return _make_content_chunk(
        _ABOVE_FLOOR_PASSAGE, "sample-page-above-floor", similarity=_ABOVE_FLOOR_SIMILARITY
    )


@pytest.fixture()
def boundary_chunk() -> ContentChunk:
    return _make_content_chunk(
        _BOUNDARY_PASSAGE, "sample-page-boundary", similarity=MINIMUM_SIMILARITY
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def _engine_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.message
        for record in caplog.records
        if record.name == _ENGINE_LOGGER and record.levelno >= logging.WARNING
    ]


class TestPromptGrounding:
    """The prompt sent to the model must contain every retrieved passage verbatim."""

    def test_prompt_contains_every_retrieved_passage(
        self,
        retriever: _FakeRetriever,
        chat_client: _FakeChatModel,
    ) -> None:
        explain(_SAMPLE_QUESTION, _SAMPLE_THEME, retriever=retriever, chat_client=chat_client)

        prompt_text = _concatenated_text(chat_client.received[0])

        assert _SAMPLE_PASSAGE_ONE in prompt_text
        assert _SAMPLE_PASSAGE_TWO in prompt_text


class TestSystemMessageContract:
    """The fixed system message must carry both hard product contracts."""

    def test_system_message_contains_grounding_contract(
        self,
        retriever: _FakeRetriever,
        chat_client: _FakeChatModel,
    ) -> None:
        explain(_SAMPLE_QUESTION, _SAMPLE_THEME, retriever=retriever, chat_client=chat_client)

        system_text = str(_system_message(chat_client.received[0]).content)

        assert _GROUNDING_CONTRACT in system_text

    def test_system_message_contains_english_output_contract(
        self,
        retriever: _FakeRetriever,
        chat_client: _FakeChatModel,
    ) -> None:
        explain(_SAMPLE_QUESTION, _SAMPLE_THEME, retriever=retriever, chat_client=chat_client)

        system_text = str(_system_message(chat_client.received[0]).content)

        assert _ENGLISH_CONTRACT in system_text


class TestWordLimit:
    """A lesson is held to 150 words and a brief answer to 80, unless other limits are injected."""

    def test_lesson_sends_the_lesson_word_limit(
        self,
        retriever: _FakeRetriever,
        chat_client: _FakeChatModel,
    ) -> None:
        explain(_SAMPLE_QUESTION, _SAMPLE_THEME, retriever=retriever, chat_client=chat_client)

        assert _LESSON_WORD_RULE in str(_system_message(chat_client.received[0]).content)

    def test_brief_answer_sends_only_the_brief_word_limit(
        self,
        retriever: _FakeRetriever,
        chat_client: _FakeChatModel,
    ) -> None:
        explain(
            _SAMPLE_QUESTION, _SAMPLE_THEME, retriever=retriever, chat_client=chat_client, brief=True
        )

        system_text = str(_system_message(chat_client.received[0]).content)
        assert _BRIEF_WORD_RULE in system_text
        assert _LESSON_WORD_RULE not in system_text

    def test_injected_word_limits_replace_the_defaults(
        self,
        retriever: _FakeRetriever,
        chat_client: _FakeChatModel,
    ) -> None:
        for brief in (False, True):
            explain(
                _SAMPLE_QUESTION,
                _SAMPLE_THEME,
                retriever=retriever,
                chat_client=chat_client,
                brief=brief,
                word_limits=_INJECTED_WORD_LIMITS,
            )

        lesson_text = str(_system_message(chat_client.received[0]).content)
        brief_text = str(_system_message(chat_client.received[1]).content)
        assert _INJECTED_LESSON_RULE in lesson_text
        assert _INJECTED_BRIEF_RULE in brief_text
        assert _LESSON_WORD_RULE not in lesson_text
        assert _BRIEF_WORD_RULE not in brief_text


class TestPromptInjectionBoundary:
    """The untrusted user_question must only ever reach the human message."""

    def test_user_question_is_in_human_message_and_not_in_system_message(
        self,
        retriever: _FakeRetriever,
        chat_client: _FakeChatModel,
    ) -> None:
        explain(_SAMPLE_QUESTION, _SAMPLE_THEME, retriever=retriever, chat_client=chat_client)

        messages = chat_client.received[0]
        human_text = str(_human_message(messages).content)
        system_text = str(_system_message(messages).content)

        assert _SAMPLE_QUESTION in human_text
        assert _SAMPLE_QUESTION not in system_text


class TestExplanationResult:
    """explain() returns the model's text paired with the chunks that grounded it."""

    def test_returns_model_text_and_retrieved_chunks(
        self,
        sample_chunks: list[ContentChunk],
        retriever: _FakeRetriever,
        chat_client: _FakeChatModel,
    ) -> None:
        result = explain(
            _SAMPLE_QUESTION, _SAMPLE_THEME, retriever=retriever, chat_client=chat_client
        )

        assert isinstance(result, Explanation)
        assert result.text == _SAMPLE_RESPONSE_TEXT
        assert result.context_chunks == tuple(sample_chunks)

    def test_reads_only_the_text_block_of_a_block_structured_response(
        self,
        retriever: _FakeRetriever,
    ) -> None:
        """A thinking block alongside the answer must not leak into the learner's text."""
        chat_client = _FakeChatModel(canned_content=_BLOCK_STRUCTURED_CONTENT)

        result = explain(
            _SAMPLE_QUESTION, _SAMPLE_THEME, retriever=retriever, chat_client=chat_client
        )

        assert result.text == _SAMPLE_RESPONSE_TEXT


class TestTruncatedResponse:
    """A response cut off at the token cap must be reported, not returned silently."""

    def test_warns_when_the_provider_stopped_at_the_token_cap(
        self,
        retriever: _FakeRetriever,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        chat_client = _FakeChatModel(canned_metadata=_TRUNCATED_METADATA)

        with caplog.at_level(logging.WARNING):
            explain(
                _SAMPLE_QUESTION, _SAMPLE_THEME, retriever=retriever, chat_client=chat_client
            )

        assert _engine_warnings(caplog)

    def test_does_not_warn_when_the_response_finished_normally(
        self,
        retriever: _FakeRetriever,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        chat_client = _FakeChatModel(canned_metadata=_COMPLETE_METADATA)

        with caplog.at_level(logging.WARNING):
            explain(
                _SAMPLE_QUESTION, _SAMPLE_THEME, retriever=retriever, chat_client=chat_client
            )

        assert not _engine_warnings(caplog)


class TestRetrieverInvocation:
    """explain() scopes retrieval to the raw question and the given theme."""

    def test_retriever_called_with_raw_question_and_theme(
        self,
        retriever: _FakeRetriever,
        chat_client: _FakeChatModel,
    ) -> None:
        explain(_SAMPLE_QUESTION, _SAMPLE_THEME, retriever=retriever, chat_client=chat_client)

        assert retriever.calls == [(_SAMPLE_QUESTION, _SAMPLE_THEME)]


class TestEmptyRetrieval:
    """With no grounding material, explain() must not invoke the model at all."""

    def test_empty_retrieval_returns_insufficient_material_without_calling_model(
        self,
        empty_retriever: _FakeRetriever,
        chat_client: _FakeChatModel,
    ) -> None:
        result = explain(
            _SAMPLE_QUESTION, _SAMPLE_THEME, retriever=empty_retriever, chat_client=chat_client
        )

        assert isinstance(result, Explanation)
        assert _INSUFFICIENT_MATERIAL_SUBSTRING in result.text
        assert result.context_chunks == ()
        assert chat_client.invocation_count == 0


class TestSimilarityFloor:
    """explain() drops chunks below MINIMUM_SIMILARITY before they reach the prompt or the result."""

    def test_below_floor_chunk_excluded_from_prompt(
        self,
        below_floor_chunk: ContentChunk,
        above_floor_chunk: ContentChunk,
        chat_client: _FakeChatModel,
    ) -> None:
        retriever = _FakeRetriever([below_floor_chunk, above_floor_chunk])

        explain(_SAMPLE_QUESTION, _SAMPLE_THEME, retriever=retriever, chat_client=chat_client)

        prompt_text = _concatenated_text(chat_client.received[0])
        assert _ABOVE_FLOOR_PASSAGE in prompt_text
        assert _BELOW_FLOOR_PASSAGE not in prompt_text

    def test_below_floor_chunk_excluded_from_context_chunks(
        self,
        below_floor_chunk: ContentChunk,
        above_floor_chunk: ContentChunk,
        chat_client: _FakeChatModel,
    ) -> None:
        retriever = _FakeRetriever([below_floor_chunk, above_floor_chunk])

        result = explain(
            _SAMPLE_QUESTION, _SAMPLE_THEME, retriever=retriever, chat_client=chat_client
        )

        assert above_floor_chunk in result.context_chunks
        assert below_floor_chunk not in result.context_chunks

    def test_chunk_at_exact_floor_is_kept(
        self,
        boundary_chunk: ContentChunk,
        chat_client: _FakeChatModel,
    ) -> None:
        """The floor is inclusive: similarity == MINIMUM_SIMILARITY passes."""
        retriever = _FakeRetriever([boundary_chunk])

        result = explain(
            _SAMPLE_QUESTION, _SAMPLE_THEME, retriever=retriever, chat_client=chat_client
        )

        assert boundary_chunk in result.context_chunks
        prompt_text = _concatenated_text(chat_client.received[0])
        assert _BOUNDARY_PASSAGE in prompt_text

    def test_all_below_floor_returns_insufficient_material_without_calling_model(
        self,
        below_floor_chunk: ContentChunk,
        chat_client: _FakeChatModel,
    ) -> None:
        """When every retrieved chunk is below the floor, explain() short-circuits like empty retrieval."""
        retriever = _FakeRetriever([below_floor_chunk])

        result = explain(
            _SAMPLE_QUESTION, _SAMPLE_THEME, retriever=retriever, chat_client=chat_client
        )

        assert isinstance(result, Explanation)
        assert _INSUFFICIENT_MATERIAL_SUBSTRING in result.text
        assert result.context_chunks == ()
        assert chat_client.invocation_count == 0


class TestExplainPassages:
    """explain_passages() writes a lesson from exactly the given passages, with no search and no floor."""

    def test_prompt_contains_every_given_passage_and_the_focus(
        self, sample_passages: list[Chunk], chat_client: _FakeChatModel
    ) -> None:
        explain_passages(_SAMPLE_QUESTION, _SAMPLE_THEME, sample_passages, chat_client=chat_client)

        human_text = str(_human_message(chat_client.received[0]).content)
        assert _SAMPLE_PASSAGE_ONE in human_text
        assert _SAMPLE_PASSAGE_TWO in human_text
        assert _SAMPLE_QUESTION in human_text

    def test_returns_an_unscored_lesson_grounded_in_exactly_the_given_passages(
        self, sample_passages: list[Chunk], chat_client: _FakeChatModel
    ) -> None:
        result = explain_passages(_SAMPLE_QUESTION, _SAMPLE_THEME, sample_passages, chat_client=chat_client)

        assert isinstance(result, Explanation)
        assert result.text == _SAMPLE_RESPONSE_TEXT
        assert result.scored is False
        assert [content.chunk for content in result.context_chunks] == sample_passages

    def test_a_passage_that_search_would_drop_below_the_floor_is_still_used(
        self, below_floor_chunk: ContentChunk, chat_client: _FakeChatModel
    ) -> None:
        passage = below_floor_chunk.chunk

        result = explain_passages(_SAMPLE_QUESTION, _SAMPLE_THEME, [passage], chat_client=chat_client)

        assert _BELOW_FLOOR_PASSAGE in _concatenated_text(chat_client.received[0])
        assert [content.chunk for content in result.context_chunks] == [passage]

    def test_uses_the_same_system_contracts_and_word_limits_as_explain(
        self, sample_passages: list[Chunk], chat_client: _FakeChatModel
    ) -> None:
        explain_passages(_SAMPLE_QUESTION, _SAMPLE_THEME, sample_passages, chat_client=chat_client)
        explain_passages(
            _SAMPLE_QUESTION, _SAMPLE_THEME, sample_passages, chat_client=chat_client,
            brief=True, word_limits=_INJECTED_WORD_LIMITS,
        )

        lesson_text = str(_system_message(chat_client.received[0]).content)
        brief_text = str(_system_message(chat_client.received[1]).content)
        for contract in (_GROUNDING_CONTRACT, _ENGLISH_CONTRACT, _LESSON_WORD_RULE):
            assert contract in lesson_text
        assert _INJECTED_BRIEF_RULE in brief_text
        assert _SAMPLE_QUESTION not in lesson_text

    def test_no_passages_returns_insufficient_material_without_calling_model(
        self, chat_client: _FakeChatModel
    ) -> None:
        result = explain_passages(_SAMPLE_QUESTION, _SAMPLE_THEME, [], chat_client=chat_client)

        assert _INSUFFICIENT_MATERIAL_SUBSTRING in result.text
        assert result.context_chunks == ()
        assert result.scored is False
        assert chat_client.invocation_count == 0


class TestExplanationScored:
    """A searched lesson is scored; an Explanation saved before the field existed loads as scored."""

    def test_explain_returns_a_scored_lesson(
        self, retriever: _FakeRetriever, chat_client: _FakeChatModel
    ) -> None:
        result = explain(_SAMPLE_QUESTION, _SAMPLE_THEME, retriever=retriever, chat_client=chat_client)

        assert result.scored is True

    def test_explanation_data_without_the_field_loads_as_scored(self, sample_chunks: list[ContentChunk]) -> None:
        saved = {"text": _SAMPLE_RESPONSE_TEXT, "context_chunks": [c.model_dump() for c in sample_chunks]}

        loaded = Explanation.model_validate(saved)

        assert loaded.scored is True
        assert loaded.context_chunks == tuple(sample_chunks)
