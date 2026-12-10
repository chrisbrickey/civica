"""Unit tests for civica.ui.mastery_view."""

from typing import Final

import pytest

from civica.domain.themes import EXAM_QUESTION_COUNTS, Theme
from civica.ui import theme
from civica.ui.mastery_view import MasteryCard, build_mastery_cards
from tests.support.planner import DEFAULT_THEME

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_THEMES: Final[tuple[Theme, ...]] = tuple(EXAM_QUESTION_COUNTS)

_NOT_STARTED: Final = "Not started"
_NEEDS_WORK: Final = "Needs work"
_ON_TRACK: Final = "On track"
_MASTERED: Final = "Mastered"

# The edges of each level band, as (mastery, expected label).
_THRESHOLD_EDGES: Final = (
    (0.0, _NEEDS_WORK),
    (0.49, _NEEDS_WORK),
    (0.50, _ON_TRACK),
    (0.79, _ON_TRACK),
    (0.80, _MASTERED),
    (1.0, _MASTERED),
)

# (saved mastery, expected percent text, expected label).
_PERCENTS: Final = (
    pytest.param(0.4268, "42%", _NEEDS_WORK, id="decimals-cut-off-not-rounded"),
    pytest.param(0.7999, "79%", _ON_TRACK, id="just-below-a-threshold-stays-below"),
    pytest.param(0.7999999999999999, "80%", _MASTERED, id="float-noise-at-a-threshold-counts-as-reaching-it"),
    pytest.param(1.0, "100%", _MASTERED, id="full"),
)

# (saved mastery or None for not started, label, ring color name, percent text color name).
_LEVEL_COLORS: Final = (
    pytest.param(0.9, _MASTERED, theme.MASTERED_RING_NAME, theme.MASTERED_TEXT_NAME, id="mastered"),
    pytest.param(0.6, _ON_TRACK, theme.ON_TRACK_RING_NAME, theme.ON_TRACK_TEXT_NAME, id="on-track"),
    pytest.param(0.2, _NEEDS_WORK, theme.NEEDS_WORK_RING_NAME, theme.NEEDS_WORK_TEXT_NAME, id="needs-work"),
    pytest.param(None, _NOT_STARTED, theme.NOT_STARTED_RING_NAME, theme.NOT_STARTED_TEXT_NAME, id="not-started"),
)

_BELOW_RANGE: Final = -0.01


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _card(mastery: float | None) -> MasteryCard:
    """The card for DEFAULT_THEME when it has `mastery` saved, or nothing saved when None."""
    saved = {} if mastery is None else {DEFAULT_THEME: mastery}
    cards = [card for card in build_mastery_cards(saved) if card.theme == DEFAULT_THEME]
    assert len(cards) == 1
    return cards[0]


# ---------------------------------------------------------------------------
# Cards
# ---------------------------------------------------------------------------


def test_there_is_one_card_per_theme_in_registry_order() -> None:
    cards = build_mastery_cards({_THEMES[-1]: 0.5})

    assert [card.theme for card in cards] == list(_THEMES)


def test_a_theme_with_no_saved_mastery_is_not_started_with_an_empty_ring_and_zero_percent() -> None:
    card = _card(None)

    assert card.level.label == _NOT_STARTED
    assert card.fraction == 0.0
    assert card.percent_text == "0%"


def test_a_saved_mastery_of_zero_is_started() -> None:
    assert _card(0.0).level.label == _NEEDS_WORK


def test_a_started_cards_ring_is_filled_to_its_mastery() -> None:
    assert _card(0.4268).fraction == pytest.approx(0.4268)


@pytest.mark.parametrize(("mastery", "label"), _THRESHOLD_EDGES)
def test_a_started_card_shows_the_level_for_its_mastery(mastery: float, label: str) -> None:
    assert _card(mastery).level.label == label


@pytest.mark.parametrize(("mastery", "percent_text", "label"), _PERCENTS)
def test_the_percent_is_whole_and_never_crosses_the_level_shown(mastery: float, percent_text: str, label: str) -> None:
    card = _card(mastery)

    assert card.percent_text == percent_text
    assert card.level.label == label


def test_a_mastery_below_zero_is_rejected() -> None:
    with pytest.raises(ValueError):
        build_mastery_cards({DEFAULT_THEME: _BELOW_RANGE})


# ---------------------------------------------------------------------------
# Colors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("mastery", "label", "ring", "text"), _LEVEL_COLORS)
def test_each_level_has_its_ring_and_percent_colors(mastery: float | None, label: str, ring: str, text: str) -> None:
    level = _card(mastery).level

    assert (level.label, level.ring, level.text) == (label, ring, text)


def test_cards_at_the_same_level_share_their_colors() -> None:
    cards = build_mastery_cards({_THEMES[0]: 0.6, _THEMES[1]: 0.7})

    assert cards[0].level == cards[1].level
