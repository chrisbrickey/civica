"""Planner tools and dependencies: what the model may call to pick what to teach or quiz next.

Tools read the user id from the injected runtime, so the model can never choose whose memory it touches.
The loop itself is extracted to civica.graph.nodes.
"""

import logging
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, cast

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, StructuredTool
from langgraph.prebuilt import ToolRuntime
from langgraph.store.base import BaseStore
from langgraph.types import Command
from pydantic import BaseModel

from civica.assessment.critic import CritiqueFn, LlmCritic
from civica.assessment.engine import generate_quiz, generate_quiz_from_groups
from civica.assessment.errors import InsufficientMaterialError, QuestionGenerationError
from civica.assessment.scoring import AnswerLogger, Quiz
from civica.assessment.store import (
    PostgresQuestionStore,
    PostgresRejectionStore,
    QuestionStore,
    RejectionStore,
)
from civica.domain.chunk import Chunk
from civica.domain.source_ref import SourceRef
from civica.domain.themes import EXAM_QUESTION_COUNTS, Theme, ThemeSlug
from civica.domain.user import UserId
from civica.explanation.engine import MINIMUM_SIMILARITY, RETRIEVAL_K, Explanation, explain
from civica.explanation.prompts import DEFAULT_WORD_LIMITS, WordLimits
from civica.graph.mastery import ThemeAnswers, section_credit
from civica.graph.router import suggest_review_theme as review_heuristic
from civica.graph.tool_names import PlannerTool
from civica.graph.trace import (
    HaltReason as HaltReason,
    PostgresTraceWriter,
    RetrievalGap,
    TraceWriter,
)
from civica.llm.client import PLANNER_PROFILE, get_chat_model
from civica.llm.usage import UsageTally
from civica.memory.records import LearnerProfile, MistakeEpisode, SessionSummary, TopicMastery
from civica.memory.store import get_store
from civica.memory.writer import get, list_records, put_planner
from civica.progress.quiz_log import log_answer, theme_answers
from civica.reflection.displayed import (
    DisplayedWriter,
    DisplayGaps,
    DisplayReport,
    PostgresDisplayedWriter,
    get_display_gaps,
)
from civica.reflection.section_picker import pick_sections
from civica.retrieval.content import ContentChunk, SearchFn, SectionReader, read_sections, search
from civica.retrieval.sections import OBJECTIVE_SECTION_IDS, ThemeSections, theme_sections

logger = logging.getLogger(__name__)

MAX_PLANNER_STEPS = 6

# Caps the quiz size the model may request, bounding generation cost per call.
MAX_QUIZ_QUESTIONS = 10

# One LearnerProfile per user lives under this key.
PROFILE_KEY = "current"

# One SessionSummary per user lives under this key.
SUMMARY_KEY = "current"


@dataclass(frozen=True)
class ToolCall:
    """One tool call the model made, with the arguments it supplied."""

    name: str
    args: Mapping[str, object]


# Bounds the previous lesson carried into the next turn, so tokens per turn stay predictable.
LESSON_EXCERPT_LIMIT = 1500


@dataclass(frozen=True)
class PreviousExchange:
    """The last completed turn, bounded: no quiz options, answers, or explanations."""

    learner_message: str
    reply: str
    lesson_excerpt: str | None
    quiz_stems: tuple[str, ...]
    # Defaulted so a checkpoint saved before this field existed still loads.
    quiz_sources: tuple[SourceRef, ...] = ()

    def __post_init__(self) -> None:
        # The checkpointer reads tuples back as lists, so restore the declared type.
        object.__setattr__(self, "quiz_stems", tuple(self.quiz_stems))
        object.__setattr__(self, "quiz_sources", tuple(self.quiz_sources))


@dataclass(frozen=True)
class PlannerContext:
    """Per-run context injected into nodes and tools; the model never sees it."""

    user_id: UserId
    usage: UsageTally | None = None


@dataclass(frozen=True)
class PlannerDeps:
    """Every seam the planner uses. None for retriever or content_model means each engine's default."""

    planner_model: BaseChatModel
    store: BaseStore
    question_store: QuestionStore
    answer_logger: AnswerLogger
    rejection_store: RejectionStore
    trace: TraceWriter
    displayed_writer: DisplayedWriter
    content_model: BaseChatModel | None = None
    retriever: SearchFn | None = None
    critic: CritiqueFn | None = None
    word_limits: WordLimits = DEFAULT_WORD_LIMITS
    theme_answers: ThemeAnswers = theme_answers
    theme_sections: ThemeSections = theme_sections
    display_gaps: DisplayGaps = get_display_gaps
    section_reader: SectionReader = read_sections
    rng: random.Random = field(default_factory=random.Random)


@dataclass(frozen=True)
class LearnerState:
    mastery: Mapping[Theme, float]
    mistakes: tuple[MistakeEpisode, ...]
    goal: str | None
    last_session: str | None


def default_planner_deps() -> PlannerDeps:
    """Production wiring; each engine keeps its own default retriever and content model."""
    return PlannerDeps(
        planner_model=get_chat_model(PLANNER_PROFILE),
        store=get_store(),
        question_store=PostgresQuestionStore(),
        answer_logger=log_answer,
        critic=LlmCritic(),
        rejection_store=PostgresRejectionStore(),
        trace=PostgresTraceWriter(),
        displayed_writer=PostgresDisplayedWriter(),
    )


def read_mastery(user_id: UserId, store: BaseStore) -> dict[Theme, float]:
    """Saved mastery for each theme that has any, in theme registry order."""
    mastery: dict[Theme, float] = {}
    for theme in EXAM_QUESTION_COUNTS:
        record = get(user_id, theme.slug, TopicMastery, store)
        if record is not None:
            mastery[theme] = record.mastery
    return mastery


def read_learner_state(user_id: UserId, store: BaseStore) -> LearnerState:
    """Mastery for recorded themes.

     Includes the stated goal, mistake episodes, and the last session."""

    mastery = read_mastery(user_id, store)
    profile = get(user_id, PROFILE_KEY, LearnerProfile, store)
    summary = get(user_id, SUMMARY_KEY, SessionSummary, store)

    return LearnerState(
        mastery=mastery,
        mistakes=tuple(list_records(user_id, MistakeEpisode, store)),
        goal=profile.goal if profile is not None else None,
        last_session=summary.summary if summary is not None else None,
    )


def _corpus_search(query: str, theme: Theme | None) -> list[ContentChunk]:
    """Default retrieve_corpus search, with the same similarity floor as teach."""
    return search(query, theme, k=RETRIEVAL_K, min_similarity=MINIMUM_SIMILARITY)


def _format_state(state: LearnerState) -> str:
    mastery = ", ".join(f"{t.slug}={m:.2f}" for t, m in state.mastery.items()) or "none recorded"
    mistakes = ", ".join(f"{m.theme.slug}/{m.question_id}" for m in state.mistakes) or "none"
    return (
        f"Goal: {state.goal or 'not stated'}\nMastery: {mastery}\nMistakes: {mistakes}\n"
        f"Last session: {state.last_session or 'none recorded'}"
    )


def _format_quiz(quiz: Quiz) -> str:
    lines: list[str] = []
    for number, question in enumerate(quiz.questions, start=1):
        options = "; ".join(f"{i}) {option}" for i, option in enumerate(question.options))
        lines.append(f"{number}. {question.text} Options: {options}")
    return "\n".join(lines)


def teach_theme(
    deps: PlannerDeps, theme: Theme, focus: str, brief: bool = False, retriever: SearchFn | None = None
) -> Explanation:
    """Explain a focus; an ungrounded lesson is logged as a retrieval gap. `retriever` overrides the deps one."""
    chosen = retriever or deps.retriever
    if chosen is None:
        lesson = explain(
            focus, theme, chat_client=deps.content_model, brief=brief, word_limits=deps.word_limits
        )
    else:
        lesson = explain(
            focus,
            theme,
            retriever=chosen,
            chat_client=deps.content_model,
            brief=brief,
            word_limits=deps.word_limits,
        )
    if not lesson.context_chunks:
        deps.trace.record_gap(RetrievalGap(theme=theme, query=focus))
    return lesson


def _lesson_groups(
    lesson: Explanation | None, theme: Theme, avoid: Sequence[SourceRef], n: int
) -> list[list[ContentChunk]]:
    """Up to n groups, one per section the lesson cited; sections not in `avoid` come first."""
    by_section: dict[SourceRef, list[ContentChunk]] = {}
    for content in lesson.context_chunks if lesson is not None else ():
        chunk = content.chunk
        if chunk.theme == theme and chunk.section_id not in OBJECTIVE_SECTION_IDS:
            ref = SourceRef(page_slug=chunk.page_slug, section_id=chunk.section_id)
            by_section.setdefault(ref, []).append(content)
    fresh = [ref for ref in by_section if ref not in avoid]
    stale = [ref for ref in by_section if ref in avoid]
    return [by_section[ref] for ref in (*fresh, *stale)[:n]]


class QuizPath(StrEnum):
    """Where a quiz's passages came from."""

    LESSON = "lesson"
    PICKED = "picked"
    SEARCH = "search"


@dataclass(frozen=True)
class _SectionPlan:
    """The passages a quiz will be written from; empty groups mean a search. Counts describe picked sections."""

    path: QuizPath
    groups: Sequence[Sequence[Chunk | ContentChunk]] = ()
    picked_gaps: int = 0
    picked_weakest: int = 0


@dataclass(frozen=True)
class PickedSections:
    """What the section picker chose for a theme, with the display report it chose from."""

    report: DisplayReport
    refs: list[SourceRef]


def pick_theme_sections(deps: PlannerDeps, user_id: UserId, theme: Theme, n: int) -> PickedSections:
    """Up to n sections for the learner on a theme: undisplayed ones first, then the weakest."""
    report = deps.display_gaps(user_id, theme)
    credit = section_credit(deps.theme_answers(user_id, theme), deps.theme_sections(theme))
    return PickedSections(report, pick_sections(report, credit, n, deps.rng))


def _picked_plan(deps: PlannerDeps, user_id: UserId, theme: Theme, n: int) -> _SectionPlan:
    """One group per section the picker chose, read by section; a search plan if nothing was picked or found."""
    picks = pick_theme_sections(deps, user_id, theme, n)
    report, picked = picks.report, picks.refs
    read = deps.section_reader(picked)
    found = [ref for ref in picked if read.get(ref)]
    if not found:
        return _SectionPlan(QuizPath.SEARCH)
    gaps = sum(ref in report.gaps for ref in found)
    return _SectionPlan(QuizPath.PICKED, [read[ref] for ref in found], gaps, len(found) - gaps)


def _plan_sections(
    deps: PlannerDeps, user_id: UserId, theme: Theme, n: int, lesson: Explanation | None, shown: Sequence[SourceRef]
) -> _SectionPlan:
    """A check from the lesson's sections, else picked sections, else a search."""
    if not 1 <= n <= MAX_QUIZ_QUESTIONS:
        raise ValueError(f"n must be between 1 and {MAX_QUIZ_QUESTIONS}")
    lesson_groups = _lesson_groups(lesson, theme, shown, n)
    if lesson_groups:
        return _SectionPlan(QuizPath.LESSON, lesson_groups)
    return _picked_plan(deps, user_id, theme, n)


def _make_quiz(
    deps: PlannerDeps, user_id: UserId, theme: Theme, n: int, plan: _SectionPlan, exclude: frozenset[str]
) -> Quiz:
    if plan.groups:
        return generate_quiz_from_groups(
            user_id, theme, plan.groups, chat_client=deps.content_model,
            question_store=deps.question_store, answer_logger=deps.answer_logger,
            critic=deps.critic, rejection_store=deps.rejection_store, exclude_stems=exclude,
        )
    if deps.retriever is None:
        return generate_quiz(
            user_id, theme, n, chat_client=deps.content_model,
            question_store=deps.question_store, answer_logger=deps.answer_logger,
            critic=deps.critic, rejection_store=deps.rejection_store, exclude_stems=exclude,
        )
    return generate_quiz(
        user_id, theme, n, retriever=deps.retriever, chat_client=deps.content_model,
        question_store=deps.question_store, answer_logger=deps.answer_logger,
        critic=deps.critic, rejection_store=deps.rejection_store, exclude_stems=exclude,
    )


def make_check(
    deps: PlannerDeps, user_id: UserId, theme: Theme, passages: Sequence[ContentChunk], exclude: frozenset[str]
) -> Quiz:
    """A one-question check written from exactly these passages."""
    return _make_quiz(deps, user_id, theme, 1, _SectionPlan(QuizPath.LESSON, [passages]), exclude)


@dataclass(frozen=True)
class QuizOutcome:
    """A section-aware quiz attempt: the quiz if one was made, and the text the planner tool reports."""

    quiz: Quiz | None
    text: str


def generate_section_quiz(
    deps: PlannerDeps,
    user_id: UserId,
    theme: Theme,
    n: int,
    *,
    lesson: Explanation | None,
    previous: PreviousExchange | None,
    turn_id: object,
) -> QuizOutcome:
    """Plan sections for a quiz and generate it; a failure is reported in the text, not raised."""
    plan = _plan_sections(deps, user_id, theme, n, lesson, previous.quiz_sources if previous else ())
    exclude = frozenset(previous.quiz_stems) if previous else frozenset()
    quiz: Quiz | None = None
    try:
        quiz = _make_quiz(deps, user_id, theme, n, plan, exclude)
    except InsufficientMaterialError as error:
        for query in error.queries:
            deps.trace.record_gap(RetrievalGap(theme=error.theme, query=query))
        text = f"No quiz could be generated: {error}"
    except QuestionGenerationError as error:
        text = f"No quiz could be generated: {error}"
    else:
        text = _format_quiz(quiz)
    shown = list(quiz.questions) if quiz is not None else []
    logger.info(
        "quiz_sections user_id=%s turn_id=%s path=%s sections=%d picked_gaps=%d picked_weakest=%d questions=%d",
        user_id, turn_id, plan.path.value, len({s for q in shown for s in q.sources}),
        plan.picked_gaps, plan.picked_weakest, len(shown),
    )
    return QuizOutcome(quiz, text)


# Args schemas by tool name. Pydantic builds each once per process, since signatures do not vary with deps.
_ARGS_SCHEMAS: dict[str, type[BaseModel]] = {}


def _planner_tool(  # type: ignore[explicit-any]
    func: Callable[..., object], name: PlannerTool
) -> StructuredTool:
    """Wrap func as a tool, reusing the cached args schema so pydantic does no per-call work."""
    if name not in _ARGS_SCHEMAS:
        built = StructuredTool.from_function(func, name=name.value)
        _ARGS_SCHEMAS[name] = cast(type[BaseModel], built.args_schema)
    return StructuredTool.from_function(func, name=name.value, args_schema=_ARGS_SCHEMAS[name])


def build_planner_tools(deps: PlannerDeps) -> list[BaseTool]:
    """The planner's tools. User_id comes from the injected runtime, not from the model."""

    def suggest_review_theme(runtime: ToolRuntime[PlannerContext]) -> str:
        """Suggest the theme the learner should review next."""
        return review_heuristic(runtime.context.user_id, store=deps.store).slug

    def read_state(runtime: ToolRuntime[PlannerContext]) -> str:
        """Read the learner's goal, mastery per theme, past mistakes, and last session."""
        return _format_state(read_learner_state(runtime.context.user_id, deps.store))

    def retrieve_corpus(theme: ThemeSlug, query: str) -> str:
        """Retrieve official corpus passages for a theme slug and a query."""
        retriever = deps.retriever or _corpus_search
        parsed = Theme.from_slug(theme)
        chunks = retriever(query, parsed)
        if not chunks:
            deps.trace.record_gap(RetrievalGap(theme=parsed, query=query))
        return "\n\n".join(c.chunk.text for c in chunks) or "No passages found."

    def teach(  # type: ignore[explicit-any]
        theme: ThemeSlug, focus: str, runtime: ToolRuntime[PlannerContext], brief: bool = False
    ) -> Command[Any]:
        """Explain a focus topic within a theme slug, grounded in the corpus.

        Set brief=true for a short follow-up answer, not a full lesson.
        """
        lesson = teach_theme(deps, Theme.from_slug(theme), focus, brief)
        message = ToolMessage(content=lesson.text, tool_call_id=runtime.tool_call_id)
        return Command(update={"lesson": lesson, "messages": [message]})

    def generate_quiz_tool(  # type: ignore[explicit-any]
        theme: ThemeSlug, n: int, runtime: ToolRuntime[PlannerContext]
    ) -> Command[Any]:
        """Generate n multiple-choice questions for a theme slug."""
        user_id, parsed = runtime.context.user_id, Theme.from_slug(theme)
        # The graph state is a mapping; the lesson and previous exchange of this turn steer the quiz.
        state = cast("Mapping[str, object]", runtime.state)
        previous = cast("PreviousExchange | None", state.get("previous_exchange"))
        lesson = cast("Explanation | None", state.get("lesson"))
        outcome = generate_section_quiz(
            deps, user_id, parsed, n, lesson=lesson, previous=previous, turn_id=state.get("turn_id")
        )
        update: dict[str, object] = {"messages": [ToolMessage(content=outcome.text, tool_call_id=runtime.tool_call_id)]}
        if outcome.quiz is not None:
            update["quiz_questions"] = list(outcome.quiz.questions)
            update["quiz_grounding"] = outcome.quiz.grounding
        return Command(update=update)

    def record_outcome(
        kind: str, key: str, value: dict[str, object], runtime: ToolRuntime[PlannerContext]
    ) -> str:
        """Record a mistake_episode for the learner."""
        put_planner(runtime.context.user_id, kind, key, value, deps.store)
        return f"Recorded {kind}."

    return [
        _planner_tool(suggest_review_theme, PlannerTool.SUGGEST_REVIEW_THEME),
        _planner_tool(read_state, PlannerTool.READ_LEARNER_STATE),
        _planner_tool(retrieve_corpus, PlannerTool.RETRIEVE_CORPUS),
        _planner_tool(teach, PlannerTool.TEACH),
        _planner_tool(generate_quiz_tool, PlannerTool.GENERATE_QUIZ),
        _planner_tool(record_outcome, PlannerTool.RECORD_OUTCOME),
    ]
