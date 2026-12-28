"""Scripted tool-calling chat model and message builders for planner tests."""

import random
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Final

from langchain_core.language_models import LanguageModelInput
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.store.memory import InMemoryStore
from pydantic import PrivateAttr

from civica.assessment.critic import CritiqueFn
from civica.assessment.prompts import QUIZ_PROMPTS
from civica.domain.chunk import Chunk
from civica.domain.source_ref import SourceRef
from civica.domain.themes import DROITS_ET_DEVOIRS, Theme
from civica.domain.user import UserId
from civica.graph.planner import PlannerDeps
from civica.graph.trace import RetrievalGap, TraceStep
from civica.memory.records import MistakeEpisode
from civica.progress.quiz_log import SourcedAnswer
from civica.reflection.displayed import DisplayedRow, DisplayGaps, DisplayReport

from tests.support.assessment import (
    FakeAnswerLogger,
    FakeChatModel,
    FakeQuestionStore,
    FakeRejectionStore,
    FakeRetriever,
)
from tests.support.llm import FakeChatModelBase

GOAL = "sample-goal"
SAMPLE_KEY = "sample-key-001"
SAMPLE_QUESTION_ID = "sample-question-id-001"
DEFAULT_THEME = DROITS_ET_DEVOIRS
MISTAKE = MistakeEpisode(theme=DEFAULT_THEME, question_id=SAMPLE_QUESTION_ID)
PLANNER_FAILURE_TEXT = "sample-planner-failure"
CONTENT_FAILURE_TEXT = "sample-content-failure"
# Seeds the section picker's random source, so picks are reproducible.
PICKER_SEED = 42

# Tool names as literals, so a rename in PlannerTool fails the tests instead of following silently.
SUGGEST_THEME: Final = "suggest_review_theme"
READ_STATE: Final = "read_learner_state"
RETRIEVE_CORPUS: Final = "retrieve_corpus"
TEACH: Final = "teach"
GENERATE_QUIZ: Final = "generate_quiz"
RECORD_OUTCOME: Final = "record_outcome"

# Bounds a held call, so a test that never releases it fails instead of hanging.
_HOLD_TIMEOUT_SECONDS = 5

# Shapes bind_tools accepts, mirroring BaseChatModel.bind_tools.
ToolLike = dict[str, Any] | type | Callable[..., Any] | BaseTool  # type: ignore[explicit-any]


def tool_call(name: str, call_id: str, **args: object) -> AIMessage:
    """A planner-model turn that requests exactly one tool call."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": dict(args), "id": call_id}])


def parallel_tool_calls(*replies: AIMessage) -> AIMessage:
    """One planner-model turn that requests every tool call of `replies`, in listing order."""
    return AIMessage(content="", tool_calls=[call for reply in replies for call in reply.tool_calls])


def final_message(text: str) -> AIMessage:
    """A planner-model turn with no tool call: the loop must stop here."""
    return AIMessage(content=text)


def _with_fresh_id(message: AIMessage, call_index: int) -> AIMessage:
    calls = [{**call, "id": f"{call['id']}-{call_index:03d}"} for call in message.tool_calls]
    return AIMessage(content=message.content, tool_calls=calls)


class FakePlannerModel(FakeChatModelBase):
    """Fake tool-calling planner model: replies with `script` in order, then `repeat` forever.

    bind_tools returns the model itself and remembers the offered tools. Every message list the
    model receives is recorded, so tests can inspect prompts and tool results at the LLM boundary.
    """

    script: tuple[AIMessage, ...] = ()
    # Emitted (with a call id unique to the invocation) once the script runs out.
    repeat: AIMessage | None = None

    _bound_tools: list[ToolLike] = PrivateAttr(default_factory=list)

    def bind_tools(  # type: ignore[explicit-any, override]
        self,
        tools: Sequence[ToolLike],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        self._bound_tools = list(tools)
        return self  # type: ignore[return-value]

    def bound_tools(self) -> list[ToolLike]:
        """The tools the planner offered the model."""
        return self._bound_tools

    def offered_tools(self) -> dict[str, dict[str, Any]]:  # type: ignore[explicit-any]
        """Each bound tool's name mapped to its JSON-schema parameters."""
        functions = [convert_to_openai_tool(tool)["function"] for tool in self._bound_tools]
        return {f["name"]: f.get("parameters", {}) for f in functions}

    def tool_output(self, call_id: str) -> str:
        """The tool result the planner sent back for `call_id`."""
        for messages in self.received:
            for message in messages:
                if isinstance(message, ToolMessage) and message.tool_call_id == call_id:
                    return str(message.content)
        raise AssertionError(f"the planner never returned a tool result for call {call_id!r}")

    def _reply_for(self, call_index: int) -> AIMessage:
        if call_index < len(self.script):
            return self.script[call_index]
        assert self.repeat is not None, f"unexpected planner call #{call_index + 1}: script exhausted"
        return _with_fresh_id(self.repeat, call_index)

    @property
    def _llm_type(self) -> str:
        return "sample-fake-planner-model"


class CallHold:
    """Pauses one call until the test releases it, so a turn can be observed in flight."""

    def __init__(self, caller: str) -> None:
        self._caller = caller
        self._held = threading.Event()
        self._released = threading.Event()

    def pause(self) -> None:
        """Called by the model inside the held call: signal it is held, then wait for release."""
        self._held.set()
        assert self._released.wait(_HOLD_TIMEOUT_SECONDS), f"the held {self._caller} call was never released"

    def wait_until_held(self) -> None:
        """Block until the turn reaches the held call."""
        assert self._held.wait(_HOLD_TIMEOUT_SECONDS), f"the {self._caller} never reached its held call"

    def release(self) -> None:
        """Let the held call continue."""
        self._released.set()


class ControlledPlannerModel(FakePlannerModel):
    """FakePlannerModel a test can hold or break at one call, to observe a turn in flight.

    Calls are counted across turns, so the indexes follow the whole `script`.
    """

    hold_at_call: int | None = None
    fail_at_call: int | None = None

    _hold: CallHold = PrivateAttr(default_factory=lambda: CallHold("planner"))

    def wait_until_held(self) -> None:
        """Block until the turn reaches the held call."""
        self._hold.wait_until_held()

    def release(self) -> None:
        """Let the held call continue."""
        self._hold.release()

    def _reply_for(self, call_index: int) -> AIMessage:
        if call_index == self.hold_at_call:
            self._hold.pause()
        if call_index == self.fail_at_call:
            raise RuntimeError(PLANNER_FAILURE_TEXT)
        return super()._reply_for(call_index)


def _is_quiz_call(messages: list[BaseMessage]) -> bool:
    """True for a quiz generator or critic call; every other content call is a lesson."""
    system = messages[0]
    quiz_systems = {QUIZ_PROMPTS.system, QUIZ_PROMPTS.critic_system}
    return isinstance(system, SystemMessage) and system.content in quiz_systems


class LessonOrQuizModel(FakeChatModelBase):
    """Fake content model: `quiz_reply` for quiz calls, `lesson` for every other call, whatever the call order.

    `fail_lessons` or `fail_quizzes` makes that kind of call raise instead.
    """

    lesson: str
    quiz_reply: str
    fail_lessons: bool = False
    fail_quizzes: bool = False

    def lesson_prompts(self) -> list[str]:
        """The human text of every lesson call, in call order."""
        return [self.human_text(i) for i, messages in enumerate(self.received) if not _is_quiz_call(messages)]

    def quiz_prompts(self) -> list[str]:
        """The human text of every quiz call, in call order."""
        return [self.human_text(i) for i, messages in enumerate(self.received) if _is_quiz_call(messages)]

    def _reply_for(self, call_index: int) -> AIMessage:
        is_quiz = _is_quiz_call(self.received[call_index])
        if (is_quiz and self.fail_quizzes) or (not is_quiz and self.fail_lessons):
            raise RuntimeError(CONTENT_FAILURE_TEXT)
        return AIMessage(content=self.quiz_reply if is_quiz else self.lesson)

    @property
    def _llm_type(self) -> str:
        return "sample-lesson-or-quiz-model"


class RendezvousModel(LessonOrQuizModel):
    """LessonOrQuizModel whose calls each wait until `parties` calls are in flight at once.

    Calls made one after the other never meet, so the first one fails at the timeout.
    """

    parties: int = 2

    _barrier: threading.Barrier = PrivateAttr()

    def model_post_init(self, context: Any) -> None:  # type: ignore[explicit-any]
        super().model_post_init(context)
        # Built once up front, so two concurrent first calls share it.
        self._barrier = threading.Barrier(self.parties, timeout=_HOLD_TIMEOUT_SECONDS)

    def _reply_for(self, call_index: int) -> AIMessage:
        self._barrier.wait()
        return super()._reply_for(call_index)

    @property
    def _llm_type(self) -> str:
        return "sample-rendezvous-model"


class HeldLessonOrQuizModel(LessonOrQuizModel):
    """LessonOrQuizModel whose first call waits until the test releases it."""

    _hold: CallHold = PrivateAttr(default_factory=lambda: CallHold("content model"))

    def wait_until_held(self) -> None:
        """Block until the turn reaches its first content call."""
        self._hold.wait_until_held()

    def release(self) -> None:
        """Let the held call continue."""
        self._hold.release()

    def _reply_for(self, call_index: int) -> AIMessage:
        if call_index == 0:
            self._hold.pause()
        return super()._reply_for(call_index)

    @property
    def _llm_type(self) -> str:
        return "sample-held-lesson-or-quiz-model"


class RealLessonFakeQuizModel(FakeChatModelBase):
    """Content model that sends lesson calls to `lesson_model` and answers quiz calls with `quiz_reply`."""

    lesson_model: BaseChatModel
    quiz_reply: str

    def _reply_for(self, call_index: int) -> AIMessage:
        messages = self.received[call_index]
        if _is_quiz_call(messages):
            return AIMessage(content=self.quiz_reply)
        reply = self.lesson_model.invoke(messages)
        assert isinstance(reply, AIMessage)
        return reply

    @property
    def _llm_type(self) -> str:
        return "sample-real-lesson-fake-quiz-model"


@dataclass
class FakeTraceWriter:
    """Keeps every step and retrieval gap in the order they were recorded."""

    steps: list[TraceStep] = field(default_factory=list)
    gaps: list[RetrievalGap] = field(default_factory=list)

    def record_step(self, step: TraceStep) -> None:
        self.steps.append(step)

    def record_gap(self, gap: RetrievalGap) -> None:
        self.gaps.append(gap)


@dataclass
class FakeDisplayedWriter:
    """Keeps every displayed row in the order it was recorded, instead of writing displayed_sources."""

    rows: list[DisplayedRow] = field(default_factory=list)

    def record(self, rows: Sequence[DisplayedRow]) -> None:
        self.rows.extend(rows)


def empty_display_gaps(user_id: UserId, theme: Theme) -> DisplayReport:
    """A report for a theme with no sections, so the picker picks nothing and quizzes search."""
    return DisplayReport(theme=theme, displayed=[], gaps=[], displayed_fraction=0.0)


class FakeSectionReader:
    """Fake SectionReader: each requested section's chunks from a fake corpus, ordered by chunk_index."""

    def __init__(self, corpus: FakeRetriever, theme: Theme = DEFAULT_THEME) -> None:
        self.corpus = corpus
        self.theme = theme

    def __call__(self, sections: Sequence[SourceRef]) -> dict[SourceRef, list[Chunk]]:
        by_section: dict[SourceRef, list[Chunk]] = {}
        for content in self.corpus.chunks(self.theme):
            ref = SourceRef(page_slug=content.chunk.page_slug, section_id=content.chunk.section_id)
            if ref in sections:
                by_section.setdefault(ref, []).append(content.chunk)
        return {ref: sorted(chunks, key=lambda c: c.chunk_index) for ref, chunks in by_section.items()}


class HeldSectionReader(FakeSectionReader):
    """FakeSectionReader whose first read waits until the test releases it."""

    def __init__(self, corpus: FakeRetriever, theme: Theme = DEFAULT_THEME) -> None:
        super().__init__(corpus, theme)
        self._hold = CallHold("section reader")
        self._reads = 0

    def wait_until_held(self) -> None:
        """Block until the turn reaches its first section read."""
        self._hold.wait_until_held()

    def release(self) -> None:
        """Let the held read continue."""
        self._hold.release()

    def __call__(self, sections: Sequence[SourceRef]) -> dict[SourceRef, list[Chunk]]:
        self._reads += 1
        if self._reads == 1:
            self._hold.pause()
        return super().__call__(sections)


@dataclass(frozen=True)
class PlannerFakes:
    """Every planner seam except the planner model; swap one with dataclasses.replace."""

    store: InMemoryStore
    retriever: FakeRetriever
    content_model: FakeChatModelBase
    question_store: FakeQuestionStore
    answer_logger: FakeAnswerLogger
    rejection_store: FakeRejectionStore
    trace: FakeTraceWriter
    # The theme's sections as theme_sections and the section reader see them.
    corpus: FakeRetriever
    displayed_writer: FakeDisplayedWriter
    display_gaps: DisplayGaps
    section_reader: FakeSectionReader
    rng: random.Random


def make_planner_fakes(store: InMemoryStore, content_model: FakeChatModelBase | None = None) -> PlannerFakes:
    """Every planner seam faked over `store`; the corpus is the retriever's sections."""
    retriever = FakeRetriever()
    return PlannerFakes(
        store=store,
        retriever=retriever,
        content_model=content_model or FakeChatModel(),
        question_store=FakeQuestionStore(),
        answer_logger=FakeAnswerLogger(),
        rejection_store=FakeRejectionStore(),
        trace=FakeTraceWriter(),
        corpus=retriever,
        displayed_writer=FakeDisplayedWriter(),
        display_gaps=empty_display_gaps,
        section_reader=FakeSectionReader(retriever),
        rng=random.Random(PICKER_SEED),
    )


def tracked_display_gaps(fakes: PlannerFakes) -> DisplayGaps:
    """Gaps over the fake corpus, minus the sections in rows the fake displayed writer has kept."""

    def display_gaps(user_id: UserId, theme: Theme) -> DisplayReport:
        universe = fakes.corpus.content_source_refs(theme)
        shown = {row.source for row in fakes.displayed_writer.rows if row.user_id == user_id}
        displayed = [ref for ref in universe if ref in shown]
        return DisplayReport(
            theme=theme,
            displayed=displayed,
            gaps=[ref for ref in universe if ref not in shown],
            displayed_fraction=len(displayed) / len(universe) if universe else 0.0,
        )

    return display_gaps


def with_section_picking(fakes: PlannerFakes, corpus: FakeRetriever, theme: Theme = DEFAULT_THEME) -> PlannerFakes:
    """Fakes whose quizzes pick sections of `corpus` on `theme`, tracking what the displayed writer records."""
    picking = replace(fakes, corpus=corpus, section_reader=FakeSectionReader(corpus, theme))
    return replace(picking, display_gaps=tracked_display_gaps(picking))


def planner_deps(
    fakes: PlannerFakes, planner_model: FakePlannerModel, critic: CritiqueFn | None = None
) -> PlannerDeps:
    """Planner dependencies with every seam faked."""
    return PlannerDeps(
        planner_model=planner_model,
        store=fakes.store,
        content_model=fakes.content_model,
        retriever=fakes.retriever,
        question_store=fakes.question_store,
        answer_logger=fakes.answer_logger,
        critic=critic,
        rejection_store=fakes.rejection_store,
        trace=fakes.trace,
        theme_answers=_fake_theme_answers(fakes),
        theme_sections=_fake_theme_sections(fakes),
        display_gaps=fakes.display_gaps,
        section_reader=fakes.section_reader,
        displayed_writer=fakes.displayed_writer,
        rng=fakes.rng,
    )


def _fake_theme_answers(fakes: PlannerFakes) -> Callable[[UserId, Theme], list[SourcedAnswer]]:
    """Answers read from the fake answer log, oldest first, each with its saved question's sources."""

    def theme_answers(user_id: UserId, theme: Theme) -> list[SourcedAnswer]:
        sources = {q.question_id: list(q.sources) for q in fakes.question_store.saved_questions}
        return [
            SourcedAnswer(is_correct=call.is_correct, sources=sources.get(call.question_id, []))
            for call in fakes.answer_logger.calls
            if call.user_id == user_id and call.theme == theme
        ]

    return theme_answers


def _fake_theme_sections(fakes: PlannerFakes) -> Callable[[Theme], dict[SourceRef, int]]:
    """Every fake corpus section on the theme, each the same size."""
    return lambda theme: {ref: 1 for ref in fakes.corpus.content_source_refs(theme)}


def scoring_deps(fakes: PlannerFakes, planner_model: FakePlannerModel) -> PlannerDeps:
    """planner_deps for answer turns; mastery reads already come from the fakes."""
    return planner_deps(fakes, planner_model)
