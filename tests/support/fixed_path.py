"""Builders, drivers and assertions for the Teach me and Quiz me fixed paths in unit tests."""

import random
from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph.state import CompiledStateGraph

from civica.domain.source_ref import SourceRef
from civica.graph.graph import InputKind, build_graph
from civica.graph.nodes import PlannerContext
from civica.graph.planner import HaltReason
from civica.graph.prompts import PLANNER_PROMPTS
from civica.graph.tool_names import PlannerTool
from civica.graph.trace import TraceStep
from civica.memory.checkpointer import state_serializer
from civica.reflection.section_picker import pick_sections
from tests.support.assessment import FakeRetriever, grouped_generation_reply
from tests.support.llm import FakeChatModelBase
from tests.support.planner import (
    PICKER_SEED,
    FakePlannerModel,
    LessonOrQuizModel,
    PlannerFakes,
    planner_deps,
    with_section_picking,
)
from tests.support.planner_graph import LESSON_TEXT, SUGGESTED_THEME, State, favor_suggested_theme
from tests.support.users import USER_ID

TEACH_ME_TEXT = "Teach me"
QUIZ_ME_TEXT = "Quiz me"
COACH_CONFIG = {"configurable": {"thread_id": f"{USER_ID}:coach"}}
CHECK_STEM = "sample-check-stem"

FIXED_SECTION_COUNT = 5

# (step_index, tool_name, halt_reason) of one trace row.
TraceRow = tuple[int, str | None, HaltReason | None]

# The full graph, as opposed to the planner subgraph.
Graph = CompiledStateGraph[Any, PlannerContext, Any, Any]  # type: ignore[explicit-any]


def fixed_fakes(
    fakes: PlannerFakes,
    content_model: FakeChatModelBase | None = None,
    section_count: int = FIXED_SECTION_COUNT,
    chunks_per_section: int = 1,
) -> PlannerFakes:
    """Fakes for a fixed-path turn: SUGGESTED_THEME is the review theme and the picker reads its sections."""
    favor_suggested_theme(fakes.store)
    corpus = FakeRetriever(section_count=section_count, chunks_per_section=chunks_per_section)
    picking = with_section_picking(fakes, corpus, SUGGESTED_THEME)
    return replace(picking, content_model=content_model or picking.content_model)


def lesson_or_check(**failures: bool) -> LessonOrQuizModel:
    return LessonOrQuizModel(lesson=LESSON_TEXT, quiz_reply=grouped_generation_reply((1, CHECK_STEM)), **failures)


def no_planner() -> FakePlannerModel:
    """A planner model that fails the turn if it is ever called."""
    return FakePlannerModel(script=())


def fixed_graph(fakes: PlannerFakes, planner_model: FakePlannerModel | None = None) -> Graph:
    """The graph on the production allow-list of state types, so fixed-path state must checkpoint."""
    deps = planner_deps(fakes, planner_model or no_planner())
    return build_graph(deps, checkpointer=InMemorySaver(serde=state_serializer()))


def coach_turn(graph: Graph, kind: InputKind, text: str) -> State:
    """One turn of the given kind on the learner's coach thread."""
    state: State = graph.invoke(
        {"kind": kind, "learner_message": text}, config=COACH_CONFIG, context=PlannerContext(user_id=USER_ID)
    )
    return state


def press(graph: Graph, kind: InputKind) -> State:
    """One button turn on the learner's coach thread."""
    return coach_turn(graph, kind, TEACH_ME_TEXT if kind is InputKind.TEACH_ME else QUIZ_ME_TEXT)


def expected_picks(fakes: PlannerFakes, n: int) -> list[SourceRef]:
    """What the picker returns for a learner with nothing shown, from the same seed the fakes use."""
    report = fakes.display_gaps(USER_ID, SUGGESTED_THEME)
    return pick_sections(report, {}, n, random.Random(PICKER_SEED))


def trace_rows(steps: Sequence[TraceStep]) -> list[TraceRow]:
    return sorted((step.step_index, step.tool_name, step.halt_reason) for step in steps)


def assert_fixed_trace(fakes: PlannerFakes, expected: list[TraceRow]) -> None:
    """One turn's rows: the fixed steps, then the fixed_path terminal row; never a planner tool."""
    steps = fakes.trace.steps
    assert trace_rows(steps) == expected
    assert len({step.turn_id for step in steps}) == 1
    assert {step.prompt_version for step in steps} == {PLANNER_PROMPTS.version}
    assert not {step.tool_name for step in steps} & {tool.value for tool in PlannerTool}


def assert_short_reply_only(state: State) -> None:
    """The turn ended with a reply and nothing to show."""
    assert state["reply"]
    assert state["lesson"] is None
    assert state["quiz_questions"] == []
    assert state["halt_reason"] == HaltReason.FIXED_PATH
