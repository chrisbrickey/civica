"""Explanation engine: answers a learner's question using only retrieved corpus passages.

Explanations are in English and retain the French vocabulary the exam uses.
"""

import logging
from collections.abc import Sequence

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ConfigDict

from civica.domain.chunk import Chunk
from civica.domain.themes import Theme
from civica.explanation.prompts import DEFAULT_WORD_LIMITS, EXPLANATION_PROMPTS, WordLimits
from civica.llm.client import EXPLANATION_PROFILE, get_chat_model
from civica.retrieval.content import ContentChunk, SearchFn, as_unscored, search

logger = logging.getLogger(__name__)

_INSUFFICIENT_MATERIAL_MESSAGE = (
    "There is insufficient official material to answer this question."
)

# Floor below which a retrieved chunk is too dissimilar to the question to ground an answer.
MINIMUM_SIMILARITY = 0.35
# Most chunks the default retriever returns for one question.
RETRIEVAL_K = 5


class Explanation(BaseModel):  # type: ignore[explicit-any]
    """An explanation for a learner question, paired with the passages that grounded it."""

    model_config = ConfigDict(frozen=True)

    text: str
    context_chunks: tuple[ContentChunk, ...]
    # False when the passages were read from a section, not searched, so no similarity was measured.
    scored: bool = True


def _build_human_message(user_question: str, chunks: list[ContentChunk]) -> HumanMessage:
    passages = "\n\n".join(chunk.chunk.text for chunk in chunks)
    content = EXPLANATION_PROMPTS.human(question=user_question, passages=passages)
    return HumanMessage(content=content)


def _grounded_search(query: str, theme: Theme | None) -> list[ContentChunk]:
    """Default retriever: search() with the similarity floor already applied."""
    return search(query, theme, k=RETRIEVAL_K, min_similarity=MINIMUM_SIMILARITY)


def explain(
    user_question: str,
    theme: Theme,
    *,
    retriever: SearchFn = _grounded_search,
    chat_client: BaseChatModel | None = None,
    brief: bool = False,
    word_limits: WordLimits = DEFAULT_WORD_LIMITS,
) -> Explanation:
    """Answer a learner's question about `theme`, grounded only in retrieved passages.

    MINIMUM_SIMILARITY is passed to the retriever to prevent retrieval of chunks
    that are not deemed 'relevant enough'.

    A brief answer is held to a shorter word limit than a lesson.

    If no passages are retrieved, the function returns early without calling the LLM to prevent free-association.
    """
    chunks = retriever(user_question, theme)

    # Re-apply the MINIMUM_SIMILARITY threshold as a backstop in case the filtering at the retrieval level compromised.
    chunks = [chunk for chunk in chunks if chunk.similarity >= MINIMUM_SIMILARITY]
    if not chunks:
        return Explanation(text=_INSUFFICIENT_MATERIAL_MESSAGE, context_chunks=())

    return _write_lesson(user_question, chunks, chat_client, brief, word_limits, scored=True)


def explain_passages(
    focus: str,
    theme: Theme,
    passages: Sequence[Chunk],
    *,
    chat_client: BaseChatModel | None = None,
    brief: bool = False,
    word_limits: WordLimits = DEFAULT_WORD_LIMITS,
) -> Explanation:
    """Write a lesson from exactly these passages, with no search and no similarity floor.

    No passages returns the insufficient-material message without calling the LLM.
    """
    chunks = as_unscored(passages)
    if not chunks:
        return Explanation(text=_INSUFFICIENT_MATERIAL_MESSAGE, context_chunks=(), scored=False)
    return _write_lesson(focus, chunks, chat_client, brief, word_limits, scored=False)


def _write_lesson(
    focus: str,
    chunks: list[ContentChunk],
    chat_client: BaseChatModel | None,
    brief: bool,
    word_limits: WordLimits,
    *,
    scored: bool,
) -> Explanation:
    """Build the lesson prompt from these chunks and call the model."""
    client = chat_client if chat_client is not None else get_chat_model(EXPLANATION_PROFILE)
    word_limit = word_limits.brief if brief else word_limits.lesson
    messages: list[BaseMessage] = [
        SystemMessage(content=EXPLANATION_PROMPTS.system(word_limit=word_limit)),
        _build_human_message(focus, chunks),
    ]
    response = client.invoke(messages)
    if EXPLANATION_PROFILE.was_truncated(response):
        logger.warning("Explanation for %r hit the generation token cap and may end mid-sentence.", focus)

    return Explanation(text=response.text, context_chunks=tuple(chunks), scored=scored)
