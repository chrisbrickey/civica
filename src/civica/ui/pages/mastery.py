"""Mastery dashboard page. Shows the signed-in user's mastery for each theme."""

import logging
from dataclasses import dataclass
from decimal import ROUND_DOWN, Decimal
from typing import Final

from nicegui import run, ui

from civica.domain.themes import EXAM_QUESTION_COUNTS
from civica.graph.planner import read_mastery
from civica.ui.auth import HOME_PATH, LOGIN_PATH, MASTERY_PATH, current_user, log_out
from civica.ui.deps import AppDeps

logger = logging.getLogger(__name__)

_FAILED_TEXT: Final = "Something went wrong. Please try again."
_NOT_STARTED_TEXT: Final = "Not started"
_HEADING: Final = "Your mastery"
_SUBTITLE: Final = "Your progress on each exam theme."
_EXPLAINER_TITLE: Final = "How mastery is calculated"

# Mastery category thresholds, applied to the stored mastery value (0 to 1)
_ON_TRACK_MIN: Final = 0.5
_MASTERED_MIN: Final = 0.8


@dataclass(frozen=True)
class _LevelStyle:
    """A level's label and the Quasar colors its card uses."""

    label: str
    ring: str
    text: str
    chip: str


_LEVELS: Final = (
    (_MASTERED_MIN, _LevelStyle("Mastered", ring="teal-7", text="teal-9", chip="bg-teal-1 text-teal-10")),
    (_ON_TRACK_MIN, _LevelStyle("On track", ring="blue-7", text="blue-9", chip="bg-blue-1 text-blue-10")),
    (0.0, _LevelStyle("Needs work", ring="orange-9", text="deep-orange-10", chip="bg-orange-1 text-deep-orange-10")),
)
_NOT_STARTED_LEVEL: Final = _LevelStyle(_NOT_STARTED_TEXT, ring="grey-5", text="grey-8", chip="bg-grey-3 text-grey-9")
_PAGE_BACKGROUND: Final = "background-color: #f5f6f8"
_RING_SIZE: Final = "112px"
_RING_PROPS: Final = "thickness=0.18 track-color=grey-3"
_CARD_CLASSES: Final = "items-center text-center gap-3 p-6 rounded-xl shadow-sm"
_CHIP_CLASSES: Final = "text-caption text-weight-medium px-3 py-1 rounded-full"
_PERCENT_STEP: Final = Decimal("1")
_CARD_GRID_CLASSES: Final = "w-full grid grid-cols-1 sm:grid-cols-2 md:grid-cols-3 lg:grid-cols-5 gap-5"
# Three lines tall, so level labels line up across cards whatever the name length.
_THEME_NAME_CLASSES: Final = "text-subtitle1 text-weight-medium leading-snug min-h-[3lh]"
_EXPLAINER: Final = (
    "Mastery is the share of each theme for which you have earned credit, weighted by section length.",
    "A correct answer earns credit in the sections referenced by a question. "
    "A wrong answer decrements the credit by the same amount. "
    "100% means full credit in every section of that theme.",
    "Mastery is a guide for measuring progress. It is not a prediction of exam scores.",
)


def _level(mastery: float) -> _LevelStyle:
    """The level for a stored mastery value."""
    for minimum, level in _LEVELS:
        if mastery >= minimum:
            return level
    raise ValueError(f"mastery out of range: {mastery}")


def _without_float_noise(mastery: float) -> float:
    """Drop float arithmetic noise (0.7999999999999999 becomes 0.8) so the level and percent agree."""
    return round(mastery, 9)


def _percent_text(mastery: float) -> str:
    # Cut off rather than round, so the shown percent never crosses a level threshold.
    percent = Decimal(str(mastery)).scaleb(2).quantize(_PERCENT_STEP, rounding=ROUND_DOWN)
    return f"{percent}%"


def register(deps: AppDeps) -> None:
    """Define the mastery dashboard route and content."""

    @ui.page(MASTERY_PATH)
    async def mastery_page() -> None:
        user = current_user()
        if user is None:
            ui.navigate.to(LOGIN_PATH)
            return

        with ui.header().classes("items-center justify-between"):
            ui.label(f"Signed in as {user.username}")
            with ui.row().classes("items-center"):
                ui.button("Back to coach", on_click=lambda: ui.navigate.to(HOME_PATH)).props(
                    "flat color=white"
                ).mark("back-to-coach")
                ui.button("Log out", on_click=lambda: log_out(user.user_id, logger)).props("flat color=white").mark("logout")

        try:
            store = deps.graph.store
            if store is None:
                raise RuntimeError("graph has no store")
            mastery = await run.io_bound(read_mastery, user.user_id, store)
        except Exception:
            logger.exception("mastery_read_failed user_id=%s", user.user_id)
            mastery = None
        if mastery is None:
            ui.label(_FAILED_TEXT).classes("text-negative")
            return

        ui.query("body").style(_PAGE_BACKGROUND)
        with ui.column().classes("w-full max-w-6xl mx-auto px-6 py-10 gap-8"):
            with ui.column().classes("gap-1"):
                ui.label(_HEADING).classes("text-h4 text-weight-bold")
                ui.label(_SUBTITLE).classes("text-subtitle1 text-grey-8")
            with ui.element("div").classes(_CARD_GRID_CLASSES):
                for theme in EXAM_QUESTION_COUNTS:
                    value = mastery.get(theme)
                    shown = 0.0 if value is None else _without_float_noise(value)
                    level = _NOT_STARTED_LEVEL if value is None else _level(shown)
                    with ui.card().props("flat").classes(_CARD_CLASSES).mark("mastery-row"):
                        with ui.circular_progress(
                            value=shown, show_value=False, size=_RING_SIZE, color=level.ring
                        ).props(_RING_PROPS):
                            ui.label(_percent_text(shown)).classes(f"text-h5 text-weight-bold text-{level.text}")
                        ui.label(theme.display_name_fr).classes(_THEME_NAME_CLASSES)
                        ui.label(level.label).classes(f"{_CHIP_CLASSES} {level.chip}")
            with ui.column().classes("w-full gap-1 text-caption text-grey-8").mark("mastery-explainer"):
                ui.label(_EXPLAINER_TITLE).classes("text-weight-bold")
                for line in _EXPLAINER:
                    ui.label(line)
