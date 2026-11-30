"""Integration tests for the mastery dashboard page."""

from decimal import ROUND_DOWN, Decimal

import psycopg
import psycopg.rows
import pytest
from langgraph.store.base import Item
from langgraph.store.memory import InMemoryStore
from nicegui import ui
from nicegui.testing import User

from civica.domain.themes import EXAM_QUESTION_COUNTS, HISTOIRE_GEOGRAPHIE_ET_CULTURE, Theme
from civica.domain.user import UserId
from civica.ui.auth import HOME_PATH
from civica.ui.turns import CoachGraph, TurnRunner
from tests.support.assessment import OPTION_COUNT, SAMPLE_CORRECT_INDEX, FakeChatModel
from tests.support.coach import (
    answer_question,
    click_marked,
    element_texts,
    finish_quiz_me,
    marked,
    script_quiz_only,
    scoring_graph,
    the,
)
from tests.support.memory import FULL_MASTERY, HALF_MASTERY, seed_mastery
from tests.support.planner import DEFAULT_THEME, ControlledPlannerModel, PlannerFakes, make_planner_fakes
from tests.support.theme import resolve, text_color
from tests.support.ui import (
    BACK_TO_COACH_MARKER,
    INTRO_OPEN_MARKER,
    LOGOUT_MARKER,
    MASTERY_EXPLAINER_MARKER,
    MASTERY_OPEN_MARKER,
    MASTERY_PATH,
    MASTERY_ROW_MARKER,
    PROMPT_INPUT_MARKER,
    SIGN_IN_MARKER,
    USERNAME,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_NOT_STARTED = "Not started"
_HEADING = "Your mastery"
_NEEDS_WORK = "Needs work"
_ON_TRACK = "On track"
_MASTERED = "Mastered"
_LEVEL_LABELS = (_NEEDS_WORK, _ON_TRACK, _MASTERED)
_SOMETHING_WENT_WRONG = "Something went wrong"
_THEMES: tuple[Theme, ...] = tuple(EXAM_QUESTION_COUNTS)

# 0.4268 shows as 42%, so the page must cut off the decimals rather than round to 43%.
_PARTIAL_MASTERY = 0.4268
_PARTIAL_PERCENT = "42%"
_SAVED_MASTERY: dict[Theme, float] = {DEFAULT_THEME: _PARTIAL_MASTERY, HISTOIRE_GEOGRAPHIE_ET_CULTURE: FULL_MASTERY}

# The edges of each level band, as (mastery, expected label).
_THRESHOLD_EDGES: tuple[tuple[float, str], ...] = (
    (0.49, _NEEDS_WORK),
    (0.50, _ON_TRACK),
    (0.79, _ON_TRACK),
    (0.80, _MASTERED),
)
# Just below the threshold, so the card must show 79% (never 80%) and "On track".
_JUST_BELOW_MASTERED = 0.7999
_JUST_BELOW_MASTERED_PERCENT = "79%"
# One theme per level, plus a fourth theme sharing the "On track" level.
_ONE_THEME_PER_LEVEL: dict[Theme, float] = {_THEMES[0]: 0.2, _THEMES[1]: 0.6, _THEMES[2]: 0.9, _THEMES[3]: 0.7}

_MASTERY_COLORS: tuple[tuple[float | None, str, str, str], ...] = (
    (0.9, _MASTERED, "#0f7a6c", "#0b5148"),
    (0.6, _ON_TRACK, "#2d4a8a", "#1b2f5c"),
    (0.2, _NEEDS_WORK, "#c55a1a", "#8f3c0c"),
    (None, _NOT_STARTED, "#9aa3b5", "#4a5368"),
)
_RING_TRACK = "#e3e8f0"

_WRONG_INDEX = (SAMPLE_CORRECT_INDEX + 1) % OPTION_COUNT
_QUIZ_ANSWER_COUNT_SQL = "SELECT COUNT(*) FROM quiz_answers"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _FailingStore(InMemoryStore):
    """A store whose reads raise, standing in for an unreachable memory store."""

    def get(self, namespace: tuple[str, ...], key: str, *, refresh_ttl: bool | None = None) -> Item | None:
        raise RuntimeError("sample-store-failure")

    async def aget(self, namespace: tuple[str, ...], key: str, *, refresh_ttl: bool | None = None) -> Item | None:
        raise RuntimeError("sample-store-failure")


def _percent(mastery: float) -> str:
    """The percent text for a mastery, with the decimals cut off."""
    percent = Decimal(str(mastery)).scaleb(2).quantize(Decimal("1"), rounding=ROUND_DOWN)
    return f"{percent}%"


def _row_texts(user: User) -> list[str]:
    """The text of each dashboard row, in page order."""
    return [" ".join(element_texts(row.descendants(include_self=True))) for row in marked(user, MASTERY_ROW_MARKER)]


def _row_for(user: User, theme: Theme) -> str:
    rows = [text for text in _row_texts(user) if theme.display_name_fr in text]
    assert len(rows) == 1, f"expected one row naming {theme.display_name_fr!r}, found {rows}"
    return rows[0]


def _card_for(user: User, theme: Theme) -> ui.element:
    cards = [
        card
        for card in marked(user, MASTERY_ROW_MARKER)
        if theme.display_name_fr in element_texts(card.descendants(include_self=True))
    ]
    assert len(cards) == 1, f"expected one card naming {theme.display_name_fr!r}, found {len(cards)}"
    return cards[0]


def _ring_in(card: ui.element) -> ui.circular_progress:
    rings = [element for element in card.descendants() if isinstance(element, ui.circular_progress)]
    assert len(rings) == 1, f"expected one progress ring in the card, found {len(rings)}"
    return rings[0]


def _ring_fraction(ring: ui.circular_progress) -> float:
    """How full the ring is, from 0 to 1, whatever scale the ring uses."""
    low = float(ring.props.get("min", 0.0))
    high = float(ring.props.get("max", 1.0))
    return (float(ring.value) - low) / (high - low)


def _ring_text(ring: ui.circular_progress) -> str:
    return " ".join(element_texts(ring.descendants()))


def _ring_color(user: User, theme: Theme) -> object:
    return _ring_in(_card_for(user, theme)).props.get("color")


def _percent_text_color(ring: ui.circular_progress) -> str | None:
    labels = [element for element in ring.descendants() if isinstance(element, ui.label)]
    assert len(labels) == 1, f"expected one percent label in the ring, found {len(labels)}"
    return text_color(labels[0])


def _level_labels_in(row: str) -> list[str]:
    return [label for label in (*_LEVEL_LABELS, _NOT_STARTED) if label in row]


def _page_order(user: User) -> list[ui.element]:
    assert user.client is not None
    return list(user.client.layout.descendants())


def _header(user: User) -> ui.element:
    return next(iter(user.find(kind=ui.header).elements))


def _header_text(user: User) -> str:
    return " ".join(element_texts(_header(user).descendants()))


def _store_contents(store: InMemoryStore) -> dict[tuple[str, ...], list[tuple[str, dict[str, object]]]]:
    """Every item in the store, keyed by namespace."""
    return {
        namespace: sorted((item.key, item.value) for item in store.search(namespace, limit=1000))
        for namespace in store.list_namespaces(limit=1000)
    }


def _quiz_answer_count(conn: psycopg.Connection[psycopg.rows.TupleRow]) -> int:
    row = conn.execute(_QUIZ_ANSWER_COUNT_SQL).fetchone()
    assert row is not None
    return int(row[0])


async def _open_dashboard(user: User) -> None:
    await user.open(MASTERY_PATH)
    await user.should_see(marker=MASTERY_ROW_MARKER)


# ---------------------------------------------------------------------------
# Rows
# ---------------------------------------------------------------------------


async def test_a_new_learner_sees_every_theme_in_registry_order(signed_in_user: User) -> None:
    await _open_dashboard(signed_in_user)

    rows = _row_texts(signed_in_user)
    assert len(rows) == len(_THEMES)
    for row, theme in zip(rows, _THEMES, strict=True):
        assert theme.display_name_fr in row


async def test_a_new_learner_sees_every_theme_not_started(signed_in_user: User) -> None:
    await _open_dashboard(signed_in_user)

    for theme in _THEMES:
        assert _NOT_STARTED in _row_for(signed_in_user, theme)


async def test_saved_mastery_shows_as_a_whole_percentage_and_other_themes_as_not_started(
    signed_in_user: User, planner_fakes: PlannerFakes, learner_id: UserId
) -> None:
    seed_mastery(planner_fakes.store, learner_id, _SAVED_MASTERY)

    await _open_dashboard(signed_in_user)

    for theme in _THEMES:
        row = _row_for(signed_in_user, theme)
        if theme in _SAVED_MASTERY:
            assert _percent(_SAVED_MASTERY[theme]) in row
            assert _NOT_STARTED not in row
        else:
            assert _NOT_STARTED in row


async def test_opening_the_dashboard_writes_nothing(
    signed_in_user: User,
    planner_fakes: PlannerFakes,
    learner_id: UserId,
    db_schema: psycopg.Connection[psycopg.rows.TupleRow],
) -> None:
    seed_mastery(planner_fakes.store, learner_id, _SAVED_MASTERY)
    store_before = _store_contents(planner_fakes.store)
    answers_before = _quiz_answer_count(db_schema)

    await _open_dashboard(signed_in_user)

    assert _store_contents(planner_fakes.store) == store_before
    assert _quiz_answer_count(db_schema) == answers_before


class TestAfterAnAnswer:
    """Reopening the dashboard after an answer turn shows the mastery that turn wrote."""

    @pytest.fixture()
    def coach_graph(self, planner_fakes: PlannerFakes, planner_model: ControlledPlannerModel) -> CoachGraph:
        return scoring_graph(planner_fakes, planner_model)

    async def test_the_answered_themes_new_mastery_shows(
        self,
        signed_in_user: User,
        planner_model: ControlledPlannerModel,
        planner_fakes: PlannerFakes,
        turn_runner: TurnRunner,
        learner_id: UserId,
    ) -> None:
        seed_mastery(planner_fakes.store, learner_id, {DEFAULT_THEME: HALF_MASTERY})
        await _open_dashboard(signed_in_user)
        assert _percent(HALF_MASTERY) in _row_for(signed_in_user, DEFAULT_THEME)
        await signed_in_user.open(HOME_PATH)
        script_quiz_only(planner_model)
        await finish_quiz_me(signed_in_user, turn_runner, learner_id)

        await answer_question(signed_in_user, turn_runner, learner_id, 0, _WRONG_INDEX)
        await _open_dashboard(signed_in_user)

        row = _row_for(signed_in_user, DEFAULT_THEME)
        assert _percent(0.0) in row
        assert _percent(HALF_MASTERY) not in row


class TestWhenTheReadFails:
    """A store that cannot be read shows an error message instead of rows."""

    @pytest.fixture()
    def planner_fakes(self, content_model: FakeChatModel) -> PlannerFakes:
        return make_planner_fakes(_FailingStore(), content_model)

    async def test_the_page_says_something_went_wrong_and_shows_no_rows(self, signed_in_user: User) -> None:
        await signed_in_user.open(MASTERY_PATH)

        await signed_in_user.should_see(_SOMETHING_WENT_WRONG)
        assert marked(signed_in_user, MASTERY_ROW_MARKER) == []


async def test_the_dashboard_explains_how_mastery_is_calculated_below_the_rows(signed_in_user: User) -> None:
    await _open_dashboard(signed_in_user)

    page = _page_order(signed_in_user)
    explainer = the(signed_in_user, MASTERY_EXPLAINER_MARKER)
    last_row = marked(signed_in_user, MASTERY_ROW_MARKER)[-1]
    assert page.index(explainer) > page.index(last_row), "the explanation should follow the rows"


# ---------------------------------------------------------------------------
# Cards
# ---------------------------------------------------------------------------


async def test_the_your_mastery_heading_sits_above_the_first_card(signed_in_user: User) -> None:
    await _open_dashboard(signed_in_user)

    page = _page_order(signed_in_user)
    headings = [element for element in page if _HEADING in element_texts([element])]
    assert len(headings) == 1, f"expected one {_HEADING!r} heading, found {len(headings)}"
    first_card = marked(signed_in_user, MASTERY_ROW_MARKER)[0]
    assert page.index(headings[0]) < page.index(first_card), "the heading should come before the cards"


@pytest.mark.parametrize(("mastery", "label"), _THRESHOLD_EDGES)
async def test_a_started_card_shows_the_level_for_its_percentage(
    signed_in_user: User, planner_fakes: PlannerFakes, learner_id: UserId, mastery: float, label: str
) -> None:
    seed_mastery(planner_fakes.store, learner_id, {DEFAULT_THEME: mastery})

    await _open_dashboard(signed_in_user)

    row = _row_for(signed_in_user, DEFAULT_THEME)
    assert _percent(mastery) in row
    assert _level_labels_in(row) == [label]


async def test_a_mastery_just_below_a_threshold_shows_a_percent_below_it(
    signed_in_user: User, planner_fakes: PlannerFakes, learner_id: UserId
) -> None:
    seed_mastery(planner_fakes.store, learner_id, {DEFAULT_THEME: _JUST_BELOW_MASTERED})

    await _open_dashboard(signed_in_user)

    row = _row_for(signed_in_user, DEFAULT_THEME)
    assert _JUST_BELOW_MASTERED_PERCENT in row
    assert _level_labels_in(row) == [_ON_TRACK]


async def test_a_started_cards_ring_is_filled_to_its_mastery_with_the_percent_inside(
    signed_in_user: User, planner_fakes: PlannerFakes, learner_id: UserId
) -> None:
    seed_mastery(planner_fakes.store, learner_id, {DEFAULT_THEME: _PARTIAL_MASTERY})

    await _open_dashboard(signed_in_user)

    ring = _ring_in(_card_for(signed_in_user, DEFAULT_THEME))
    assert _ring_fraction(ring) == pytest.approx(_PARTIAL_MASTERY, abs=0.005)
    assert _PARTIAL_PERCENT in _ring_text(ring)


async def test_a_not_started_card_shows_an_empty_ring_with_zero_percent_and_not_started(signed_in_user: User) -> None:
    await _open_dashboard(signed_in_user)

    ring = _ring_in(_card_for(signed_in_user, DEFAULT_THEME))
    assert _ring_fraction(ring) == 0.0
    assert _percent(0.0) in _ring_text(ring)
    assert _level_labels_in(_row_for(signed_in_user, DEFAULT_THEME)) == [_NOT_STARTED]


async def test_the_ring_color_follows_the_level(
    signed_in_user: User, planner_fakes: PlannerFakes, learner_id: UserId
) -> None:
    seed_mastery(planner_fakes.store, learner_id, _ONE_THEME_PER_LEVEL)

    await _open_dashboard(signed_in_user)

    colors = [_ring_color(signed_in_user, theme) for theme in _ONE_THEME_PER_LEVEL]
    needs_work, on_track, mastered, also_on_track = colors
    assert len({needs_work, on_track, mastered}) == 3, "each level should have its own ring color"
    assert also_on_track == on_track, "cards at the same level should share a ring color"


@pytest.mark.parametrize(
    ("mastery", "label", "ring_color", "percent_color"), _MASTERY_COLORS, ids=[row[1] for row in _MASTERY_COLORS]
)
async def test_each_level_shows_its_ring_and_percent_colors(
    signed_in_user: User,
    planner_fakes: PlannerFakes,
    learner_id: UserId,
    mastery: float | None,
    label: str,
    ring_color: str,
    percent_color: str,
) -> None:
    if mastery is not None:
        seed_mastery(planner_fakes.store, learner_id, {DEFAULT_THEME: mastery})

    await _open_dashboard(signed_in_user)

    assert _level_labels_in(_row_for(signed_in_user, DEFAULT_THEME)) == [label]
    ring = _ring_in(_card_for(signed_in_user, DEFAULT_THEME))
    assert resolve(ring.props.get("color")) == ring_color
    assert _percent_text_color(ring) == percent_color
    assert resolve(ring.props.get("track-color")) == _RING_TRACK


# ---------------------------------------------------------------------------
# Access and navigation
# ---------------------------------------------------------------------------


async def test_a_signed_out_visitor_is_sent_to_sign_in(ui_user: User) -> None:
    await ui_user.open(MASTERY_PATH)

    await ui_user.should_see(marker=SIGN_IN_MARKER)
    await ui_user.should_not_see(marker=MASTERY_ROW_MARKER)


async def test_the_coach_header_has_a_mastery_button_between_the_intro_button_and_log_out(
    signed_in_user: User,
) -> None:
    header_order = list(_header(signed_in_user).descendants())
    markers = (INTRO_OPEN_MARKER, MASTERY_OPEN_MARKER, LOGOUT_MARKER)

    for marker in markers:
        assert the(signed_in_user, marker) in header_order, f"{marker!r} should sit in the header"
    positions = [header_order.index(the(signed_in_user, marker)) for marker in markers]
    assert positions == sorted(positions), f"header order should be {markers}"


async def test_the_mastery_button_opens_the_dashboard(signed_in_user: User) -> None:
    click_marked(signed_in_user, MASTERY_OPEN_MARKER)

    await signed_in_user.should_see(marker=MASTERY_ROW_MARKER)
    assert len(_row_texts(signed_in_user)) == len(_THEMES)


async def test_the_dashboard_header_shows_the_username_back_to_coach_and_log_out(signed_in_user: User) -> None:
    await _open_dashboard(signed_in_user)

    assert USERNAME in _header_text(signed_in_user)
    header = list(_header(signed_in_user).descendants())
    for marker in (BACK_TO_COACH_MARKER, LOGOUT_MARKER):
        assert the(signed_in_user, marker) in header, f"{marker!r} should sit in the header"


async def test_back_to_coach_returns_to_the_coach_page(signed_in_user: User) -> None:
    await _open_dashboard(signed_in_user)

    click_marked(signed_in_user, BACK_TO_COACH_MARKER)

    await signed_in_user.should_see(marker=PROMPT_INPUT_MARKER)
    await signed_in_user.should_not_see(marker=MASTERY_ROW_MARKER)


async def test_log_out_from_the_dashboard_returns_to_sign_in(signed_in_user: User) -> None:
    await _open_dashboard(signed_in_user)

    click_marked(signed_in_user, LOGOUT_MARKER)

    await signed_in_user.should_see(marker=SIGN_IN_MARKER)
