"""Integration tests for the comprehensive color scheme across web app."""

from typing import Final

import pytest
from nicegui.testing import User

from civica.ui.auth import HOME_PATH, LOGIN_PATH, REGISTER_PATH
from tests.support.coach import the
from tests.support.theme import (
    background,
    brand_colors,
    button_fill,
    button_text_color,
    declared_rem,
    header,
    page_background,
    shipped_css,
)
from tests.support.ui import (
    BACK_TO_COACH_MARKER,
    INTRO_OPEN_MARKER,
    LOGOUT_MARKER,
    MASTERY_OPEN_MARKER,
    MASTERY_PATH,
    PROMPT_INPUT_MARKER,
    QUIZ_ME_MARKER,
    SUBMIT_MARKER,
    TEACH_ME_MARKER,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_PRIMARY: Final = "#2d4a8a"
_HEADER: Final = "#1b2a4e"
_PAGE: Final = "#edf1f7"
_WHITE: Final = "#ffffff"
_LESSON_BUBBLE: Final = "#d5e3f6"
_LEARNER_BUBBLE: Final = "#dfe5ef"
_QUIZ_OUTLINE: Final = "#7f9fd4"
_BUBBLE_TEXT: Final = "#14213d"
_OLD_BUBBLE: Final = "#81c784"

_LEARNER_TEXT_SELECTOR: Final = ".q-message-text--sent .q-message-text-content"
_LESSON_BODY_REM: Final = 1.0
_PROMPT_TEXT_REM: Final = 1.1
_DEV_PANEL_SELECTOR: Final = ".civica-dev-panel"
# Small enough to stay secondary to the lesson, large enough to read.
_SMALLEST_DEV_PANEL_REM: Final = 0.8
# Below Quasar's default button size, but large enough to stay an easy tap target on a phone.
_SMALL_BUTTON_SIZES: Final = frozenset({"sm"})
_SMALLEST_TAPPABLE_REM: Final = 0.85
_DEFAULT_BUTTON_REM: Final = 1.0

_SIGNED_IN_PATHS: Final = (HOME_PATH, MASTERY_PATH)
_SIGNED_OUT_PATHS: Final = (LOGIN_PATH, REGISTER_PATH)
_COACH_COLORS: Final = {
    "lesson bubble": _LESSON_BUBBLE,
    "learner bubble": _LEARNER_BUBBLE,
    "quiz outline and hook": _QUIZ_OUTLINE,
    "bubble text": _BUBBLE_TEXT,
}
_HEADER_BUTTONS: Final = (
    (HOME_PATH, INTRO_OPEN_MARKER),
    (HOME_PATH, MASTERY_OPEN_MARKER),
    (HOME_PATH, TEACH_ME_MARKER),
    (HOME_PATH, QUIZ_ME_MARKER),
    (MASTERY_PATH, BACK_TO_COACH_MARKER),
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


async def _open(user: User, path: str) -> None:
    """Open a signed-in page and wait until its header is drawn."""
    await user.open(path)
    await user.should_see(marker=LOGOUT_MARKER)


# ---------------------------------------------------------------------------
# App-wide colors
# ---------------------------------------------------------------------------


async def test_quasar_primary(ui_user: User) -> None:
    await ui_user.open(LOGIN_PATH)

    assert brand_colors().get("primary") == _PRIMARY


@pytest.mark.parametrize("path", _SIGNED_IN_PATHS, ids=["coach", "mastery"])
async def test_the_header_is_navy(signed_in_user: User, path: str) -> None:
    await _open(signed_in_user, path)

    assert background(header(signed_in_user)) == _HEADER


@pytest.mark.parametrize("path", _SIGNED_IN_PATHS, ids=["coach", "mastery"])
async def test_signed_in_pages_use_the_page_color(signed_in_user: User, path: str) -> None:
    await _open(signed_in_user, path)

    assert page_background(signed_in_user) == _PAGE


@pytest.mark.parametrize("path", _SIGNED_OUT_PATHS, ids=["sign-in", "register"])
async def test_sign_in_and_register_use_the_page_color(ui_user: User, path: str) -> None:
    await ui_user.open(path)

    assert page_background(ui_user) == _PAGE


# ---------------------------------------------------------------------------
# Coach page
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("color", _COACH_COLORS.values(), ids=_COACH_COLORS.keys())
async def test_the_coach_page_ships_the_bubble_and_quiz_colors(signed_in_user: User, color: str) -> None:
    await signed_in_user.should_see(marker=PROMPT_INPUT_MARKER)

    assert color in shipped_css(signed_in_user)


async def test_the_coach_page_drops_the_old_green_bubble(signed_in_user: User) -> None:
    await signed_in_user.should_see(marker=PROMPT_INPUT_MARKER)

    assert _OLD_BUBBLE not in shipped_css(signed_in_user)


async def test_the_learners_message_text_is_close_to_the_lesson_body_size(signed_in_user: User) -> None:
    await signed_in_user.should_see(marker=PROMPT_INPUT_MARKER)

    size = declared_rem(signed_in_user, _LEARNER_TEXT_SELECTOR, "font-size")
    assert size is not None, "the page sets no rem font size for the learner's message text"
    assert _LESSON_BODY_REM <= size <= _PROMPT_TEXT_REM, f"learner text is {size}rem"


async def test_the_dev_panel_text_follows_the_base_size_and_stays_below_the_lesson_body(signed_in_user: User) -> None:
    await signed_in_user.should_see(marker=PROMPT_INPUT_MARKER)

    size = declared_rem(signed_in_user, _DEV_PANEL_SELECTOR, "font-size")
    assert size is not None, "the dev panel sets no rem font size, so it ignores the base text size"
    assert _SMALLEST_DEV_PANEL_REM <= size < _LESSON_BODY_REM, f"dev panel text is {size}rem"


def _is_small_but_tappable(size: object) -> bool:
    if size in _SMALL_BUTTON_SIZES:
        return True
    if isinstance(size, str) and size.endswith("rem"):
        return _SMALLEST_TAPPABLE_REM <= float(size.removesuffix("rem")) < _DEFAULT_BUTTON_REM
    return False


async def test_the_send_button_is_dense_and_slightly_smaller_but_still_tappable(signed_in_user: User) -> None:
    await signed_in_user.should_see(marker=SUBMIT_MARKER)

    button = the(signed_in_user, SUBMIT_MARKER)
    assert button.props.get("dense") is True, "the send button should stay dense"
    size = button.props.get("size")
    assert _is_small_but_tappable(size), f"send button size is {size!r}"


# ---------------------------------------------------------------------------
# Header buttons
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("path", "marker"), _HEADER_BUTTONS, ids=[f"{p}:{m}" for p, m in _HEADER_BUTTONS])
async def test_header_buttons_are_flat_with_white_text(signed_in_user: User, path: str, marker: str) -> None:
    await _open(signed_in_user, path)

    button = the(signed_in_user, marker)
    assert button.props.get("flat") is True, f"{marker!r} should be flat on the header"
    assert button_text_color(button) == _WHITE, f"{marker!r} should have white text on the header"


@pytest.mark.parametrize("path", _SIGNED_IN_PATHS, ids=["coach", "mastery"])
async def test_log_out_is_filled_with_the_primary_color(signed_in_user: User, path: str) -> None:
    await _open(signed_in_user, path)

    assert button_fill(the(signed_in_user, LOGOUT_MARKER)) == _PRIMARY

