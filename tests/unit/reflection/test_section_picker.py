"""Unit tests for civica.reflection.section_picker, the pure section choice behind quizzes."""

import random
from collections.abc import Mapping

import pytest

from civica.domain.source_ref import SourceRef
from civica.domain.themes import DROITS_ET_DEVOIRS
from civica.reflection.displayed import DisplayReport
from civica.reflection.section_picker import pick_sections

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_THEME = DROITS_ET_DEVOIRS
_SEED = 42
# Enough seeds that every ordering of two or three items shows up at least once.
_SEEDS = range(50)


def _ref(name: str) -> SourceRef:
    return SourceRef(page_slug="sample-page", section_id=f"section-{name}")


_GAPS = [_ref("gap-1"), _ref("gap-2"), _ref("gap-3")]
_RIGHT = _ref("answered-right")
_WRONG = _ref("answered-wrong")
_HALF = _ref("answered-half")
_UNSCORED = _ref("shown-never-answered")
_TIED_1 = _ref("tied-1")
_TIED_2 = _ref("tied-2")

_FULL_CREDIT = 1.0
_HALF_CREDIT = 0.5
_NO_CREDIT = 0.0


def _report(gaps: list[SourceRef], displayed: list[SourceRef]) -> DisplayReport:
    total = len(gaps) + len(displayed)
    return DisplayReport(
        theme=_THEME,
        displayed=sorted(displayed, key=lambda r: (r.page_slug, r.section_id)),
        gaps=sorted(gaps, key=lambda r: (r.page_slug, r.section_id)),
        displayed_fraction=len(displayed) / total if total else 0.0,
    )


def _pick(
    report: DisplayReport, credit: Mapping[SourceRef, float], n: int, seed: int = _SEED
) -> list[SourceRef]:
    return pick_sections(report, credit, n, random.Random(seed))


_DISPLAYED = [_RIGHT, _WRONG, _HALF]
_CREDIT = {_RIGHT: _FULL_CREDIT, _WRONG: _NO_CREDIT, _HALF: _HALF_CREDIT}


# ---------------------------------------------------------------------------
# Gaps first
# ---------------------------------------------------------------------------


class TestGapsFirst:
    """Sections never shown come before any displayed section, in random order."""

    def test_only_gaps_are_picked_when_there_are_enough(self) -> None:
        picked = _pick(_report(_GAPS, _DISPLAYED), _CREDIT, len(_GAPS) - 1)

        assert len(picked) == len(_GAPS) - 1
        assert set(picked) <= set(_GAPS)

    def test_gap_order_comes_from_the_random_source(self) -> None:
        report = _report(_GAPS, [])

        orders = {tuple(_pick(report, {}, len(_GAPS), seed)) for seed in _SEEDS}

        assert len(orders) > 1
        assert all(set(order) == set(_GAPS) for order in orders)

    def test_the_same_seed_picks_the_same_sections(self) -> None:
        report = _report(_GAPS, _DISPLAYED)

        assert _pick(report, _CREDIT, len(_GAPS)) == _pick(report, _CREDIT, len(_GAPS))


# ---------------------------------------------------------------------------
# Then the weakest displayed sections
# ---------------------------------------------------------------------------


class TestWeakestDisplayedNext:
    """With too few gaps, displayed sections follow from the lowest section credit up."""

    def test_displayed_sections_follow_the_gaps_by_lowest_credit(self) -> None:
        picked = _pick(_report(_GAPS, _DISPLAYED), _CREDIT, len(_GAPS) + 2)

        assert set(picked[: len(_GAPS)]) == set(_GAPS)
        assert picked[len(_GAPS) :] == [_WRONG, _HALF]

    def test_a_section_answered_wrongly_comes_back_before_one_answered_correctly(self) -> None:
        picked = _pick(_report([], [_RIGHT, _WRONG]), {_RIGHT: _FULL_CREDIT, _WRONG: _NO_CREDIT}, 1)

        assert picked == [_WRONG]

    def test_a_displayed_section_missing_from_credit_counts_as_zero(self) -> None:
        picked = _pick(_report([], [_HALF, _UNSCORED]), {_HALF: _HALF_CREDIT}, 1)

        assert picked == [_UNSCORED]

    def test_ties_in_credit_are_broken_by_the_random_source(self) -> None:
        report = _report([], [_TIED_1, _TIED_2])
        credit = {_TIED_1: _HALF_CREDIT, _TIED_2: _HALF_CREDIT}

        firsts = {_pick(report, credit, 1, seed)[0] for seed in _SEEDS}

        assert firsts == {_TIED_1, _TIED_2}


# ---------------------------------------------------------------------------
# Bounds
# ---------------------------------------------------------------------------


class TestBounds:
    """The picker returns at most n distinct sections, never more than the theme has."""

    def test_never_more_sections_than_the_theme_has_and_none_twice(self) -> None:
        report = _report(_GAPS, _DISPLAYED)
        theme_size = len(_GAPS) + len(_DISPLAYED)

        picked = _pick(report, _CREDIT, theme_size + 3)

        assert len(picked) == theme_size
        assert len(set(picked)) == len(picked)
        assert set(picked) == set(_GAPS) | set(_DISPLAYED)

    @pytest.mark.parametrize("n", [0, -1])
    def test_a_non_positive_count_picks_nothing(self, n: int) -> None:
        assert _pick(_report(_GAPS, _DISPLAYED), _CREDIT, n) == []

    def test_a_theme_with_no_sections_picks_nothing(self) -> None:
        assert _pick(_report([], []), {}, len(_GAPS)) == []
