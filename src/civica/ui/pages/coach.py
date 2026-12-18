"""The coach: the learner's message and the finished lesson with its sources and questions."""

import logging
import random
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from string import ascii_uppercase
from typing import Final

from langgraph.types import StateSnapshot
from nicegui import run, ui

from civica.domain.user import UserId
from civica.graph.graph import GraphInput, InputKind
from civica.graph.planner import read_learner_state
from civica.ui.deps import AppDeps
from civica.ui.dev_panel import DevPanel, TurnPanels, build_error_panel, build_turn_panels
from civica.ui.intro import draw_intro_card
from civica.ui.turn_view import (
    AnswerView,
    QuizItemView,
    SourceView,
    TurnView,
    build_turn_view,
    group_by_page,
)
from civica.ui.theme import BUBBLE_TEXT, LEARNER_BUBBLE, LESSON_BUBBLE, QUIZ_OUTLINE
from civica.ui.turns import ActiveTurn, TurnAlreadyRunning, TurnStatus, coach_config

logger = logging.getLogger(__name__)

# Called with a question's id and the chosen option index.
OnAnswer = Callable[[str, int], None]

# Decoration while a turn runs, not real progress: one generic word that names no tool, step, or outside source.
SPINNER_VERBS: Final = (
    "Thinking…",
    "Pondering…",
    "Reflecting…",
    "Composing…",
    "Drafting…",
    "Preparing…",
)

PROMPT_HINT: Final = "Ask a question or request a topic"
_MAX_PROMPT_LENGTH: Final = 1000
_VIA_TYPED: Final = "typed"
_VIA_TEACH_ME: Final = "teach_me"
_VIA_QUIZ_ME: Final = "quiz_me"
_VIA_ANSWER: Final = "answer"
_TEACH_ME_TEXT: Final = "Teach me"
_QUIZ_ME_TEXT: Final = "Quiz me"
CORRECT_TEXTS: Final = ("That's correct!", "Correct, well done!", "Yes, that's right!")
MISSED_TEXT: Final = "Not quite."
_SUBMIT_TEXT: Final = "Submit"
_FAILED_TEXT: Final = "Something went wrong. Please try again."
_ALREADY_RUNNING_TEXT: Final = "A turn is already running"
_FALLBACK_NOTE: Final = "This is a fallback lesson."
_SOURCES_TITLE: Final = "Sources for this lesson"
_UNTITLED_SECTION: Final = "Passage"
_QUIZ_TITLE: Final = "Check your comprehension"
_PANEL_TITLE: Final = "Developer panel"
_UNKNOWN_ERROR: Final = "unknown"
# expanded-icon stops Quasar rotating the closed chevron.
_COMPACT_PROPS: Final = "dense dense-toggle switch-toggle-side expand-icon=chevron_right expanded-icon=expand_more"
# A dense radio's circle is half its size, so 2rem gives a circle about one line of text tall.
_RADIO_PROPS: Final = "dense size=2rem"
# Dense and a bit smaller than default so it lines up with the prompt field, yet still easy to tap.
_SEND_PROPS: Final = "dense size=0.9rem"
# Lesson width plus room for the learner's bubble to sit offset to the right, as in a chat app.
_COLUMN_CLASSES: Final = "w-full mx-auto max-w-[60rem]"
# Developer mode drops the cap so each panel fits beside its response.
_DEV_COLUMN_CLASSES: Final = "w-full mx-auto"
_POLL_SECONDS: Final = 0.1
_VERB_SECONDS: Final = 3.0
# Lets a list directly after a paragraph line render as a list; keeps NiceGUI's default extras.
_LESSON_MARKDOWN_EXTRAS: Final = [*ui.markdown.default_extras, "cuddled-lists"]

# Lesson lines stay readable and headings near body size; the sources sit as a quiet footer in the lesson bubble.
_THEME_CSS: Final = f""":root {{
  --civica-lesson-bubble: {LESSON_BUBBLE}; --civica-learner-bubble: {LEARNER_BUBBLE};
  --civica-quiz-outline: {QUIZ_OUTLINE}; --civica-bubble-text: {BUBBLE_TEXT};
}}"""
_LESSON_CSS: Final = _THEME_CSS + """
/* Sizes are in rem, so they follow the base text size set in theme.py. */
:root {
  --civica-panel-width: min(50rem, calc(100vw - 48px));
  --civica-bubble-padding: 0.8rem; --civica-hook-width: 40px;
}
.q-message-text--received { color: var(--civica-lesson-bubble); }
.q-message-text--sent { color: var(--civica-learner-bubble); }
/* Quasar paints the bubble with currentColor, so the text color goes on the content. */
.q-message-text--received .q-message-text-content, .q-message-text--sent .q-message-text-content { color: var(--civica-bubble-text); }
.q-message-sent { align-self: flex-end; }
/* Rounded on every corner, no speech tail. The :before tail is a Quasar internal. */
.q-message-text { border-radius: 0.7rem; min-height: 0; }
.q-message-text:before { display: none; }
.q-message-text--received { padding: var(--civica-bubble-padding); }
.q-message-text--sent { padding: 0.5rem var(--civica-bubble-padding); }
.q-message-text--sent .q-message-text-content { font-size: 1.05rem; }
/* The lesson bubble and the welcome card share one outer width; the bubble's padding sits inside it. */
.civica-panel { width: var(--civica-panel-width); }
/* On narrow screens the quick actions show only their icon; the tooltip names them. Quasar's .block is !important, so collapse the label instead of hiding it. */
@media (max-width: 600px) {
  .civica-quick-action .q-btn__content > span:not(.q-icon) { font-size: 0; }
  .civica-quick-action .q-icon { margin-right: 0; }
}
.civica-lesson-body { width: calc(var(--civica-panel-width) - 2 * var(--civica-bubble-padding)); }
/* After a lesson the quiz hangs off it by a hooked line; its right edge meets the bubble's. */
.civica-quiz-thread { margin-top: -8px; gap: 0; flex-wrap: nowrap; }
.civica-quiz-hook {
  flex-shrink: 0; width: 24px; height: 36px; margin-left: 16px;
  border-left: 3px solid var(--civica-quiz-outline); border-bottom: 3px solid var(--civica-quiz-outline); border-radius: 0 0 0 10px;
}
.civica-quiz { width: var(--civica-panel-width); border: 3px solid var(--civica-quiz-outline); padding: 1.2rem 1.3rem; }
.civica-quiz .q-icon { font-size: 1.65rem; }
.civica-quiz .text-weight-medium { font-size: 1.06rem; font-weight: 600; }
/* Dense radios sit too close together; this spaces the options two lines apart. */
.civica-quiz .q-radio { font-size: 1rem; min-height: 2rem; }
.civica-quiz .q-btn { font-size: 0.95rem; font-weight: 700; padding: 0.35rem 1.2rem; }
.civica-quiz-thread .civica-quiz { width: calc(var(--civica-panel-width) - var(--civica-hook-width)); }
.civica-quiz-thread .civica-quiz { margin-top: 18px; }
.nicegui-markdown.civica-lesson { line-height: 1.6; }
.nicegui-markdown.civica-lesson h1 { font-size: 1.06rem; line-height: 1.3; font-weight: 700; margin: 0 0 0.35rem; }
.nicegui-markdown.civica-lesson :is(h2, h3, h4, h5, h6) {
  font-size: 1rem; line-height: 1.4; font-weight: 700; margin: 0.75rem 0 0.25rem;
}
.nicegui-markdown.civica-lesson ul { margin: 0.25rem 0 0.5rem; padding-left: 1.5rem; }
.nicegui-markdown.civica-lesson > :first-child { margin-top: 0; }
.civica-quiz-result { white-space: pre-line; }
/* The prompt and the spinner verb sit alone in open space, so they read small at body size. */
.civica-prompt .q-field__native, .civica-running { font-size: 1.1rem; }
.civica-sources { margin-top: 0.7rem; border-top: 1px solid rgba(0, 0, 0, 0.18); font-size: 0.95rem; }
.civica-sources .q-item { min-height: 0; padding: 0.5rem 0 0.25rem; }
.civica-sources .q-item__section--side { min-width: 0; padding-right: 6px; color: inherit; }
.civica-sources .nicegui-expansion-content { padding: 0 0 0 18px; gap: 0; align-items: stretch; }
.civica-source-page { font-weight: 500; opacity: 0.75; margin-top: 4px; }
.civica-source-passage {
  white-space: pre-line; background: rgba(255, 255, 255, 0.45); border-radius: 4px; padding: 8px 10px; margin: 2px 0 6px;
}
/* Developer mode. Panel sizes are in rem to follow the base text size; monospace reads large, so it sits below body size. */
.civica-dev-row { width: 100%; flex-wrap: wrap; align-items: flex-start; gap: 12px; }
.civica-dev-panel {
  font-family: ui-monospace, Menlo, Consolas, monospace; font-size: 0.85rem; line-height: 1.4; gap: 0.15rem;
  flex: 1 1 22rem; min-width: 0; max-width: 100%; padding: 0.55rem 0.7rem; border: 1px solid rgba(128, 128, 128, 0.5); border-radius: 4px;
}
.civica-dev-panel .civica-dev-value { overflow-wrap: anywhere; padding-left: 0.85rem; }
"""


# ---------------------------------------------------------------------------
# Drawing a turn
# ---------------------------------------------------------------------------


def _draw_dev_panel(panel: DevPanel) -> None:
    """The panel's lines as small monospace text: each label, then its values."""
    with ui.column().classes("civica-dev-panel").mark("dev-panel"):
        ui.label(_PANEL_TITLE).classes("text-weight-bold")
        for line in panel.lines:
            ui.label(line.label)
            for value in line.values:
                ui.label(value).classes("civica-dev-value")


@contextmanager
def _beside(panel: DevPanel | None) -> Iterator[None]:
    """Draw a response inside a row that also holds its panel; without a panel the response is drawn alone."""
    if panel is None:
        yield
        return
    with ui.row().classes("civica-dev-row").mark("dev-row"):
        yield
        _draw_dev_panel(panel)


def _draw_sources(sources: tuple[SourceView, ...]) -> None:
    """One closed footer; sources grouped under their page, each opening to its passage."""
    pages = group_by_page(sources)
    with ui.expansion(_SOURCES_TITLE).props(_COMPACT_PROPS).classes("w-full civica-sources"):
        for page in pages:
            ui.label(page.page_title).classes("civica-source-page")
            for source in page.sources:
                with ui.expansion(source.section_heading or _UNTITLED_SECTION).props(_COMPACT_PROPS).classes("w-full"):
                    ui.label(source.passage).classes("civica-source-passage")


def _draw_lesson(view: TurnView, lesson_text: str) -> None:
    # One column, so the lesson and its sources share a single bubble.
    with ui.chat_message().mark("coach-lesson"), ui.column().classes("w-full gap-0 civica-lesson-body"):
        ui.markdown(lesson_text, extras=_LESSON_MARKDOWN_EXTRAS).classes("civica-lesson")
        if view.sources:
            _draw_sources(view.sources)


def _draw_answer_result(item: QuizItemView, answer: AnswerView) -> None:
    """The verdict, and for a wrong answer the correct option and the stored explanation."""
    with ui.column().classes("civica-quiz-result").mark("quiz-result"):
        if answer.is_correct:
            ui.label(random.choice(CORRECT_TEXTS))
            return
        letter = ascii_uppercase[item.correct_index]
        ui.label(f"{MISSED_TEXT} The answer is {letter}. {item.options[item.correct_index]}")
        ui.label(item.explanation)


def _draw_question(item: QuizItemView, answer: AnswerView | None, on_answer: OnAnswer) -> None:
    """One question: lettered radio and a submit button. Once answered it is locked and shows its result."""
    labels = {index: f"{letter}. {option}" for index, (letter, option) in enumerate(zip(ascii_uppercase, item.options))}
    radio = ui.radio(labels, value=answer.chosen_index if answer is not None else None).props(_RADIO_PROPS)
    submit = ui.button(_SUBMIT_TEXT).mark("quiz-check")
    if answer is not None:
        radio.disable()
        submit.disable()
        _draw_answer_result(item, answer)
        return
    submit.set_enabled(False)
    radio.on_value_change(lambda event: submit.set_enabled(event.value is not None))

    def submit_choice() -> None:
        if radio.value is not None:
            on_answer(item.question_id, radio.value)

    submit.on_click(submit_choice)


def _draw_quiz_card(items: tuple[QuizItemView, ...], answers: Mapping[str, AnswerView], on_answer: OnAnswer) -> None:
    """All questions in one card, numbered and lettered; an answered question is locked."""
    with ui.card().classes("civica-quiz").mark("coach-quiz"):
        with ui.row().classes("items-center gap-2"):
            ui.icon("o_quiz")
            ui.label(_QUIZ_TITLE).classes("text-weight-medium")
        for number, item in enumerate(items, start=1):
            ui.separator()
            ui.label(f"{number}. {item.text}").classes("text-weight-medium")
            _draw_question(item, answers.get(item.question_id), on_answer)


def _draw_quiz(view: TurnView, on_answer: OnAnswer) -> None:
    """After a lesson the card hangs off it by a hooked line; on its own it has none."""
    if view.lesson_text is None:
        _draw_quiz_card(view.quiz_items, view.answers, on_answer)
        return
    with ui.row().classes("civica-quiz-thread"):
        ui.element().classes("civica-quiz-hook").mark("coach-quiz-hook")
        _draw_quiz_card(view.quiz_items, view.answers, on_answer)


def _draw_view(view: TurnView, panels: TurnPanels | None, on_answer: OnAnswer) -> None:
    """A saved turn, in generation order: message, lesson, questions, reply, fallback note. Panels only in developer mode."""
    panels = panels or TurnPanels(None, None, None)
    ui.chat_message(view.learner_message, sent=True)
    if view.notice is not None:
        ui.label(view.notice).classes("text-negative")
        return
    if view.lesson_text is not None:
        with _beside(panels.lesson):
            _draw_lesson(view, view.lesson_text)
    if view.quiz_items:
        with _beside(panels.quiz):
            _draw_quiz(view, on_answer)
    if view.reply:
        with _beside(panels.reply), ui.chat_message().mark("coach-reply"):
            ui.markdown(view.reply)
    if view.is_fallback:
        ui.label(_FALLBACK_NOTE).classes("text-caption")


def _draw_running(turn: ActiveTurn) -> None:
    """The learner's message and a spinner whose verb changes every few seconds."""
    ui.chat_message(turn.learner_message, sent=True)
    with ui.row().classes("items-center gap-2 civica-running"):
        ui.spinner()
        verb = ui.label(random.choice(SPINNER_VERBS)).mark("spinner-verb")

    def next_verb() -> None:
        verb.set_text(random.choice([text for text in SPINNER_VERBS if text != verb.text]))

    ui.timer(_VERB_SECONDS, next_verb)


def _draw_failed(turn: ActiveTurn, panel: DevPanel | None) -> None:
    ui.chat_message(turn.learner_message, sent=True)
    with _beside(panel):
        ui.label(_FAILED_TEXT).classes("text-negative")


def _draw_read_failed() -> None:
    ui.label(_FAILED_TEXT).classes("text-negative")


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------


def _quick_action(slot: ui.element, icon: str, text: str, marker: str) -> ui.button:
    """A flat header button with an icon, a label that hides on narrow screens, and a tooltip."""
    with slot:
        button = ui.button(text, icon=icon).props("flat color=white").classes("civica-quick-action").mark(marker)
        with button:
            ui.tooltip(text)
    return button


class _CoachPage:
    """One page visit: draws the saved turn and follows any live turn of the user, from this tab or another."""

    def __init__(self, deps: AppDeps, user_id: UserId, quick_actions: ui.element) -> None:
        self._deps = deps
        self._user_id = user_id
        self._followed: ActiveTurn | None = None
        self._drawn_running = False

        ui.add_css(_LESSON_CSS)
        column = ui.column().classes(_DEV_COLUMN_CLASSES if deps.dev_mode else _COLUMN_CLASSES).mark("coach-column")
        with column:
            self._turn_area = ui.column().classes("w-full").mark("coach-chat")
            # The prompt is page content right after the turn area, not a footer.
            with ui.row().classes("w-full items-center no-wrap"):
                self._prompt = ui.input(placeholder=PROMPT_HINT).props(f"maxlength={_MAX_PROMPT_LENGTH}").classes("grow civica-prompt")
                self._prompt.mark("prompt-input")
                self._send = ui.button(icon="send").props(_SEND_PROPS).mark("prompt-submit")
        self._teach_me = _quick_action(quick_actions, "o_school", _TEACH_ME_TEXT, "teach-me")
        self._quiz_me = _quick_action(quick_actions, "o_quiz", _QUIZ_ME_TEXT, "quiz-me")
        self._teach_me.on_click(lambda: self._submit(_TEACH_ME_TEXT, _VIA_TEACH_ME, InputKind.TEACH_ME))
        self._quiz_me.on_click(lambda: self._submit(_QUIZ_ME_TEXT, _VIA_QUIZ_ME, InputKind.QUIZ_ME))
        self._send.on_click(self._submit_typed)
        self._prompt.on("keydown.enter", self._submit_typed)

    async def open(self) -> None:
        """Draw what the thread holds now, then keep following the user's turns."""
        live = self._deps.turn_runner.active(self._user_id)
        if live is not None:
            self._follow(live)
            found = "running_turn"
        else:
            found = await self._show_saved_turn()
        logger.info("coach_page_open user_id=%s found=%s", self._user_id, found)
        ui.timer(_POLL_SECONDS, self._tick)

    def _show(self, draw: Callable[[], None]) -> None:
        self._turn_area.clear()
        with self._turn_area:
            draw()

    def _set_locked(self, locked: bool) -> None:
        self._prompt.set_enabled(not locked)
        self._send.set_enabled(not locked)
        self._teach_me.set_enabled(not locked)
        self._quiz_me.set_enabled(not locked)

    def _follow(self, turn: ActiveTurn) -> None:
        self._followed, self._drawn_running = turn, False
        self._set_locked(True)

    def _submit_typed(self) -> None:
        self._submit(self._prompt.value, _VIA_TYPED)

    def _submit(self, message: str, via: str, kind: InputKind = InputKind.MESSAGE) -> None:
        """Start a turn from typed text or a quick-action button."""
        text = message.strip()
        if not text or self._followed is not None:
            return
        graph_input: GraphInput = {"kind": kind, "learner_message": text}
        if self._start(graph_input, via) and via == _VIA_TYPED:
            self._prompt.set_value("")

    def _submit_answer(self, question_id: str, chosen_index: int) -> None:
        """Start an answer turn for one quiz question."""
        if self._followed is not None:
            return
        graph_input: GraphInput = {
            "kind": InputKind.ANSWER,
            "question_id": question_id,
            "chosen_index": chosen_index,
        }
        self._start(graph_input, _VIA_ANSWER, question_id)

    def _start(self, graph_input: GraphInput, via: str, question_id: str | None = None) -> bool:
        """Log the request and run the turn, following it. False when the user already has a turn running."""
        detail = f" question_id={question_id}" if question_id is not None else ""
        logger.info("turn_request user_id=%s via=%s%s", self._user_id, via, detail)
        try:
            turn = self._deps.turn_runner.start(self._user_id, graph_input)
        except TurnAlreadyRunning:
            logger.info("turn_rejected user_id=%s reason=already_running", self._user_id)
            ui.notify(_ALREADY_RUNNING_TEXT)
            return False
        self._follow(turn)
        return True

    async def _tick(self) -> None:
        live = self._deps.turn_runner.active(self._user_id)
        if live is not None and live is not self._followed:
            self._follow(live)
        turn = self._followed
        if turn is None:
            return
        if live is not None:
            if not self._drawn_running:
                self._drawn_running = True
                self._show(lambda: _draw_running(turn))
            return
        # The turn has ended: let go of it and show the outcome.
        self._followed = None
        outcome = turn.snapshot()
        if outcome.status is TurnStatus.FAILED:
            panel = build_error_panel(outcome.error_type or _UNKNOWN_ERROR) if self._deps.dev_mode else None
            self._show(lambda: _draw_failed(turn, panel))
        else:
            await self._show_saved_turn()
        self._set_locked(False)

    async def _read_panels(self, snapshot: StateSnapshot | None) -> TurnPanels | None:  # type: ignore[explicit-any]
        """The developer panels of the saved turn, with the learner state read now. None when not in developer mode."""
        store = self._deps.graph.store
        if not self._deps.dev_mode or snapshot is None or store is None:
            return None
        learner = await run.io_bound(read_learner_state, self._user_id, store)
        # io_bound returns None only when the app is shutting down.
        return build_turn_panels(snapshot, coach_config(self._user_id), learner) if learner is not None else None

    async def _show_saved_turn(self) -> str:
        """Draw the turn saved on the thread and say what was found."""
        try:
            snapshot = await run.io_bound(self._deps.graph.get_state, coach_config(self._user_id))
            view = build_turn_view(snapshot) if snapshot is not None else None
            panels = await self._read_panels(snapshot) if view is not None and view.notice is None else None
        except Exception:
            logger.exception("coach_read_failed user_id=%s", self._user_id)
            self._show(_draw_read_failed)
            return "read_failed"
        if view is None:
            self._show(draw_intro_card)
            return "no_turn"
        self._show(lambda: _draw_view(view, panels, self._submit_answer))
        return "unfinished_turn" if view.notice is not None else "saved_turn"


async def render(deps: AppDeps, user_id: UserId, quick_actions: ui.element) -> None:
    """Build the coach for one page visit; its quick-action buttons go inside the given container."""
    await _CoachPage(deps, user_id, quick_actions).open()
