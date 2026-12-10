"""Shapes a learner's saved mastery into the cards the mastery dashboard shows."""

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import ROUND_DOWN, Decimal
from typing import Final

from civica.domain.themes import EXAM_QUESTION_COUNTS, Theme
from civica.ui.theme import (
    MASTERED_RING_NAME,
    MASTERED_TEXT_NAME,
    NEEDS_WORK_RING_NAME,
    NEEDS_WORK_TEXT_NAME,
    NOT_STARTED_RING_NAME,
    NOT_STARTED_TEXT_NAME,
    ON_TRACK_RING_NAME,
    ON_TRACK_TEXT_NAME,
)

# Mastery category thresholds, applied to the stored mastery value (0 to 1)
_ON_TRACK_MIN: Final = 0.5
_MASTERED_MIN: Final = 0.8
_PERCENT_STEP: Final = Decimal("1")


@dataclass(frozen=True)
class MasteryLevel:
    """A level's label and the theme color names its card uses."""

    label: str
    ring: str
    text: str


@dataclass(frozen=True)
class MasteryCard:
    """One theme's card: how full its ring is, the percent inside it, and its level."""

    theme: Theme
    fraction: float
    percent_text: str
    level: MasteryLevel


_LEVELS: Final = (
    (_MASTERED_MIN, MasteryLevel("Mastered", ring=MASTERED_RING_NAME, text=MASTERED_TEXT_NAME)),
    (_ON_TRACK_MIN, MasteryLevel("On track", ring=ON_TRACK_RING_NAME, text=ON_TRACK_TEXT_NAME)),
    (0.0, MasteryLevel("Needs work", ring=NEEDS_WORK_RING_NAME, text=NEEDS_WORK_TEXT_NAME)),
)
_NOT_STARTED_LEVEL: Final = MasteryLevel("Not started", ring=NOT_STARTED_RING_NAME, text=NOT_STARTED_TEXT_NAME)


def _level(mastery: float) -> MasteryLevel:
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


def _card(theme: Theme, saved: float | None) -> MasteryCard:
    if saved is None:
        return MasteryCard(theme, 0.0, _percent_text(0.0), _NOT_STARTED_LEVEL)
    shown = _without_float_noise(saved)
    return MasteryCard(theme, shown, _percent_text(shown), _level(shown))


def build_mastery_cards(mastery: Mapping[Theme, float]) -> tuple[MasteryCard, ...]:
    """One card per exam theme, in registry order. Raises ValueError for a mastery below zero."""
    return tuple(_card(theme, mastery.get(theme)) for theme in EXAM_QUESTION_COUNTS)
