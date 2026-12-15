"""Builders and invokers for the compiled planner subgraph in unit tests."""

import re
from dataclasses import replace
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph
from langgraph.store.memory import InMemoryStore

from civica.assessment.critic import CritiqueFn
from civica.domain.themes import EXAM_QUESTION_COUNTS, VIVRE_DANS_LA_SOCIETE_FRANCAISE
from civica.graph.nodes import PlannerContext, build_planner_graph
from civica.graph.planner import HaltReason
from civica.graph.prompts import PLANNER_PROMPTS
from civica.graph.trace import TraceStep
from tests.support.assessment import FakeRetriever
from tests.support.memory import FULL_MASTERY, seed_mastery
from tests.support.planner import (
    DEFAULT_THEME,
    GENERATE_QUIZ,
    GOAL,
    SUGGEST_THEME,
    TEACH,
    FakePlannerModel,
    PlannerFakes,
    planner_deps,
    tool_call,
)
from tests.support.users import USER_ID


LEARNER_MESSAGE = "sample-learner-message-001"
SECOND_LEARNER_MESSAGE = "sample-learner-message-002"

THREAD_ID = "sample-thread-001"
FINAL_TEXT = "sample-final-reply"
SECOND_FINAL_TEXT = "sample-second-final-reply"

LESSON_TEXT = "sample-lesson-text"
FOCUS = "sample-focus"
QUERY = "sample-query"

UNKNOWN_KIND = "sample-unknown-kind"
UNKNOWN_TOOL = "sample-unknown-tool"
SAMPLE_ARG_VALUE = "sample-arg-value"

# Provider metadata on replies
NODES_LOGGER = "civica.graph.nodes"

SUGGESTED_THEME = VIVRE_DANS_LA_SOCIETE_FRANCAISE

QUIZ_SIZE = 2
COMPREHENSION_CHECK_SIZE = 1

# Final graph state keys: the subgraph's output contract.
REPLY = "reply"
HALT_REASON = "halt_reason"
TOOL_CALLS = "tool_calls"
LESSON = "lesson"
QUIZ_QUESTIONS = "quiz_questions"
QUIZ_GROUNDING = "quiz_grounding"

# A field that would tell the learner-facing model which option is correct.
ANSWER_FIELD = re.compile(
    r"""["']?\b(correct_index|correct_answer|correct_option|answer_index|answer)\b["']?\s*[:=]""",
    re.IGNORECASE,
)

# Well-formed values for kinds the planner must never write, so only the allowlist can refuse them.
FORBIDDEN_WRITES: dict[str, dict[str, object]] = {
    "learner_profile": {"goal": GOAL},
    "topic_mastery": {"theme": DEFAULT_THEME.slug, "mastery": FULL_MASTERY},
    UNKNOWN_KIND: {"sample-field": "sample-value"},
}

TOPIC_MASTERY_ARGS: dict[str, object] = {
    "kind": "topic_mastery",
    "key": DEFAULT_THEME.slug,
    "value": FORBIDDEN_WRITES["topic_mastery"],
}

# Final graph state, keyed by the names above.
State = dict[str, Any]  # type: ignore[explicit-any]
PlannerGraph = CompiledStateGraph[Any, PlannerContext, Any, Any]  # type: ignore[explicit-any]


def compile_graph(
    fakes: PlannerFakes, planner_model: FakePlannerModel, critic: CritiqueFn | None = None
) -> PlannerGraph:
    """The planner subgraph, compiled once so several turns can share a thread."""
    return build_planner_graph(planner_deps(fakes, planner_model, critic)).compile(
        checkpointer=InMemorySaver(), store=fakes.store
    )


def invoke(
    graph: PlannerGraph,
    *,
    learner_message: str = LEARNER_MESSAGE,
) -> State:
    """One learner turn on THREAD_ID for USER_ID; returns the final graph state."""
    state: State = graph.invoke(
        {"learner_message": learner_message},
        config={"configurable": {"thread_id": THREAD_ID}},
        context=PlannerContext(user_id=USER_ID),
    )
    return state


def run(
    fakes: PlannerFakes,
    planner_model: FakePlannerModel,
    *,
    critic: CritiqueFn | None = None,
) -> State:
    return invoke(compile_graph(fakes, planner_model, critic))


def scripted(*turns: AIMessage) -> FakePlannerModel:
    return FakePlannerModel(script=tuple(turns))


def repeat_forever() -> FakePlannerModel:
    return FakePlannerModel(repeat=tool_call(SUGGEST_THEME, "call-forever"))


def favor_suggested_theme(store: InMemoryStore) -> None:
    """Master every theme except SUGGESTED_THEME."""
    seed_mastery(
        store,
        USER_ID,
        {theme: (0.0 if theme == SUGGESTED_THEME else FULL_MASTERY) for theme in EXAM_QUESTION_COUNTS},
    )


def teach(call_id: str, theme_slug: str = DEFAULT_THEME.slug) -> AIMessage:
    return tool_call(TEACH, call_id, theme=theme_slug, focus=FOCUS)


def quiz(call_id: str, n: int, theme_slug: str = DEFAULT_THEME.slug) -> AIMessage:
    return tool_call(GENERATE_QUIZ, call_id, theme=theme_slug, n=n)


def empty_retrieval(fakes: PlannerFakes) -> PlannerFakes:
    return replace(fakes, retriever=FakeRetriever(section_count=0))


def assert_fallback_reply(state: State) -> None:
    """The learner got a lesson as the reply, never an error."""
    assert state[LESSON] is not None
    assert state[REPLY] == state[LESSON].text


def previous_exchange(messages: list[BaseMessage]) -> tuple[str, str]:
    """The (learner, coach) pair placed between the system prompt and the current turn."""
    layout = [type(m).__name__ for m in messages[:3]]
    assert layout == ["SystemMessage", "HumanMessage", "AIMessage"], f"no previous exchange in {layout}"
    _, learner, coach = messages[:3]
    assert isinstance(coach, AIMessage)
    assert not coach.tool_calls
    return str(learner.content), str(coach.content)


def humans(messages: list[BaseMessage]) -> list[str]:
    return [str(m.content) for m in messages if isinstance(m, HumanMessage)]


def by_step(steps: list[TraceStep]) -> list[TraceStep]:
    """Rows may be written in any order; step_index gives the turn's order."""
    return sorted(steps, key=lambda s: s.step_index)


def assert_one_turn(steps: list[TraceStep], halt_reason: HaltReason, tool_call_count: int) -> None:
    """Every row shares the turn; steps are numbered 0.. and end in exactly one terminal row."""
    ordered = by_step(steps)
    assert ordered
    assert len({s.turn_id for s in ordered}) == 1
    assert all(s.user_id == USER_ID for s in ordered)
    assert all(s.thread_id == THREAD_ID for s in ordered)
    assert all(s.prompt_version == PLANNER_PROMPTS.version for s in ordered)
    assert [s.step_index for s in ordered] == list(range(tool_call_count + 1))
    terminal = ordered[-1]
    assert terminal.halt_reason == halt_reason
    assert terminal.tool_name is None
    assert terminal.tool_args is None
    assert all(s.halt_reason is None and s.tool_name is not None for s in ordered[:-1])
