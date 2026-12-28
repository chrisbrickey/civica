"""The fixed nodes behind the Teach me and Quiz me buttons."""

import logging
import uuid
from typing import TYPE_CHECKING, Final, Protocol

from langgraph.runtime import Runtime

from civica.domain.source_ref import SourceRef
from civica.domain.chunk import Chunk
from civica.explanation.engine import RETRIEVAL_K, explain_passages
from civica.graph.nodes import PlannerContext, finish_update, trace_step
from civica.graph.planner import (
    HaltReason,
    PlannerDeps,
    PreviousExchange,
    ToolCall,
    generate_section_quiz,
    make_check,
    pick_theme_sections,
)
from civica.graph.router import suggest_review_theme
from civica.graph.trace import RetrievalGap

if TYPE_CHECKING:
    from civica.graph.graph import GraphState

logger = logging.getLogger(__name__)


class FixedNode(Protocol):
    def __call__(self, state: "GraphState", runtime: Runtime[PlannerContext]) -> dict[str, object]: ...


TEACH_ME_OPEN: Final = "teach_me_open"
TEACH_ME_PICK: Final = "teach_me_pick"
TEACH_ME_LESSON: Final = "teach_me_lesson"
TEACH_ME_CHECK: Final = "teach_me_check"
TEACH_ME_JOIN: Final = "teach_me_join"
QUIZ_ME_OPEN: Final = "quiz_me_open"
QUIZ_ME: Final = "quiz_me"
FIXED_FINISH: Final = "fixed_finish"

# The planner prompt asks for quizzes of this size.
FIXED_QUIZ_SIZE: Final = 3

_NOTHING_TO_TEACH_REPLY: Final = "I could not find course material to teach right now. Please try again later."
_LESSON_FAILED_REPLY: Final = "I could not prepare a lesson right now. Please try again."
_QUIZ_FAILED_REPLY: Final = "I could not prepare a quiz right now. Please try again."
_LESSON_READY_REPLY: Final = "Here is your lesson."
_QUIZ_READY_REPLY: Final = "Here is your quiz."

# Step indexes of the trace rows a Teach me turn writes.
_PICK_STEP: Final = 0
_LESSON_STEP: Final = 1
_CHECK_STEP: Final = 2

# The per-turn fields a node that opens a turn clears.
_TURN_RESET: Final[dict[str, object]] = {
    "tool_calls": [], "halt_reason": None, "reply": "", "lesson": None,
    "quiz_questions": [], "quiz_grounding": None, "answered": {}, "passages": [],
}


def _open_turn() -> dict[str, object]:
    return {"turn_id": str(uuid.uuid4()), **_TURN_RESET}


def _section_text(passages: list[Chunk]) -> str:
    first = passages[0]
    return f"{first.page_slug}/{first.section_id}"


def _end_turn(
    deps: PlannerDeps, runtime: Runtime[PlannerContext], turn_id: str, calls: list[ToolCall], reply: str
) -> dict[str, object]:
    """The update that ends a turn with only a short reply, after writing the terminal trace row."""
    trace_step(deps, runtime, turn_id, len(calls), halt_reason=HaltReason.FIXED_PATH)
    return {"tool_calls": calls, "reply": reply, "halt_reason": HaltReason.FIXED_PATH, "passages": []}


def make_teach_me_open(deps: PlannerDeps) -> FixedNode:
    def teach_me_open(state: "GraphState", runtime: Runtime[PlannerContext]) -> dict[str, object]:
        """Open the turn before any read, so its id is logged first."""
        return _open_turn()

    return teach_me_open


def make_teach_me_pick(deps: PlannerDeps) -> FixedNode:
    def teach_me_pick(state: "GraphState", runtime: Runtime[PlannerContext]) -> dict[str, object]:
        """Pick the review theme and one section, and read its passages."""
        user_id = runtime.context.user_id
        turn_id = state["turn_id"]
        theme = suggest_review_theme(user_id, store=deps.store)
        picked = pick_theme_sections(deps, user_id, theme, 1).refs
        ref: SourceRef | None = picked[0] if picked else None
        passages = (deps.section_reader([ref]).get(ref, []) if ref else [])[:RETRIEVAL_K]
        section = f"{ref.page_slug}/{ref.section_id}" if ref else None
        call = ToolCall(TEACH_ME_PICK, {"theme": theme.slug, "section": section})
        trace_step(deps, runtime, turn_id, _PICK_STEP, call=call)
        if not passages:
            deps.trace.record_gap(RetrievalGap(theme=theme, query=section or theme.display_name_fr))
            return _end_turn(deps, runtime, turn_id, [call], _NOTHING_TO_TEACH_REPLY)
        return {"tool_calls": [call], "passages": passages}

    return teach_me_pick


def _branch_call(name: str, passages: list[Chunk]) -> ToolCall:
    return ToolCall(name, {"theme": passages[0].theme.slug, "section": _section_text(passages)})


def make_teach_me_lesson(deps: PlannerDeps) -> FixedNode:
    def teach_me_lesson(state: "GraphState", runtime: Runtime[PlannerContext]) -> dict[str, object]:
        """Write the lesson from the picked passages. A failure leaves no lesson."""
        passages = state["passages"]
        theme = passages[0].theme
        trace_step(deps, runtime, state["turn_id"], _LESSON_STEP, call=_branch_call(TEACH_ME_LESSON, passages))
        try:
            lesson = explain_passages(
                theme.display_name_fr, theme, passages, chat_client=deps.content_model, word_limits=deps.word_limits
            )
        except Exception:
            logger.exception("teach_me_lesson failed turn_id=%s", state["turn_id"])
            return {"lesson": None}
        return {"lesson": lesson}

    return teach_me_lesson


def make_teach_me_check(deps: PlannerDeps) -> FixedNode:
    def teach_me_check(state: "GraphState", runtime: Runtime[PlannerContext]) -> dict[str, object]:
        """Write a one-question check from the same passages. A failure leaves no questions."""
        passages = state["passages"]
        theme = passages[0].theme
        trace_step(deps, runtime, state["turn_id"], _CHECK_STEP, call=_branch_call(TEACH_ME_CHECK, passages))
        previous: PreviousExchange | None = state.get("previous_exchange")
        exclude = frozenset(previous.quiz_stems) if previous else frozenset()
        try:
            quiz = make_check(deps, runtime.context.user_id, theme, passages, exclude)
        except Exception:
            logger.exception("teach_me_check failed turn_id=%s", state["turn_id"])
            return {"quiz_questions": [], "quiz_grounding": None}
        return {"quiz_questions": list(quiz.questions), "quiz_grounding": quiz.grounding}

    return teach_me_check


def make_teach_me_join(deps: PlannerDeps) -> FixedNode:
    def teach_me_join(state: "GraphState", runtime: Runtime[PlannerContext]) -> dict[str, object]:
        """Combine the branches: no lesson means no check, and a lesson stands without its check."""
        passages = state["passages"]
        calls = [*state["tool_calls"], _branch_call(TEACH_ME_LESSON, passages), _branch_call(TEACH_ME_CHECK, passages)]
        lesson = state["lesson"]
        if lesson is None or not lesson.context_chunks:
            update = _end_turn(deps, runtime, state["turn_id"], calls, _LESSON_FAILED_REPLY)
            return update | {"lesson": None, "quiz_questions": [], "quiz_grounding": None}
        return _end_turn(deps, runtime, state["turn_id"], calls, _LESSON_READY_REPLY)

    return teach_me_join


def make_quiz_me_open(deps: PlannerDeps) -> FixedNode:
    def quiz_me_open(state: "GraphState", runtime: Runtime[PlannerContext]) -> dict[str, object]:
        """Open the turn before any model call, so its id is logged first."""
        return _open_turn()

    return quiz_me_open


def make_quiz_me(deps: PlannerDeps) -> FixedNode:
    def quiz_me(state: "GraphState", runtime: Runtime[PlannerContext]) -> dict[str, object]:
        """Generate a quiz on the review theme from picked sections, in the turn already open."""
        user_id = runtime.context.user_id
        turn_id = state["turn_id"]
        theme = suggest_review_theme(user_id, store=deps.store)
        call = ToolCall(QUIZ_ME, {"theme": theme.slug, "n": FIXED_QUIZ_SIZE})
        trace_step(deps, runtime, turn_id, 0, call=call)
        outcome = generate_section_quiz(
            deps, user_id, theme, FIXED_QUIZ_SIZE, lesson=None, previous=state.get("previous_exchange"), turn_id=turn_id
        )
        if outcome.quiz is None:
            return _end_turn(deps, runtime, turn_id, [call], _QUIZ_FAILED_REPLY)
        shown = {"quiz_questions": list(outcome.quiz.questions), "quiz_grounding": outcome.quiz.grounding}
        return _end_turn(deps, runtime, turn_id, [call], _QUIZ_READY_REPLY) | shown

    return quiz_me


def make_fixed_finish(deps: PlannerDeps) -> FixedNode:
    def fixed_finish(state: "GraphState", runtime: Runtime[PlannerContext]) -> dict[str, object]:
        """Record what was shown, save the turn as the previous exchange, and clear the passages."""
        update = finish_update(
            deps, runtime, turn_id=state["turn_id"], learner_message=state["learner_message"],
            reply=state["reply"], lesson=state["lesson"], questions=state["quiz_questions"],
        )
        return update | {"passages": []}

    return fixed_finish
