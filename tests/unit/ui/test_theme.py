"""Unit tests for civica.ui.theme: text and button pairs meet WCAG AA contrast."""

from typing import Final

import pytest

from civica.ui import theme

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_AA_MINIMUM: Final = 4.5

# (name, foreground, background) for each text or button pair in the story table.
_PAIRS: Final = (
    ("text on page", theme.TEXT, theme.PAGE),
    ("text on card", theme.TEXT, theme.CARD),
    ("muted text on page", theme.MUTED_TEXT, theme.PAGE),
    ("muted text on card", theme.MUTED_TEXT, theme.CARD),
    ("header text on header", theme.HEADER_TEXT, theme.HEADER),
    ("primary button text", theme.ON_PRIMARY, theme.PRIMARY),
    ("learner bubble text", theme.BUBBLE_TEXT, theme.LEARNER_BUBBLE),
    ("lesson bubble text", theme.BUBBLE_TEXT, theme.LESSON_BUBBLE),
    ("mastered percent on card", theme.MASTERED_TEXT, theme.CARD),
    ("on track percent on card", theme.ON_TRACK_TEXT, theme.CARD),
    ("needs work percent on card", theme.NEEDS_WORK_TEXT, theme.CARD),
    ("not started percent on card", theme.NOT_STARTED_TEXT, theme.CARD),
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _luminance(hex_color: str) -> float:
    """WCAG relative luminance of a #rrggbb color."""
    channels = [int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    linear = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
    return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]


def _contrast(first: str, second: str) -> float:
    lighter, darker = sorted((_luminance(first), _luminance(second)), reverse=True)
    return (lighter + 0.05) / (darker + 0.05)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("foreground", "background"), [p[1:] for p in _PAIRS], ids=[p[0] for p in _PAIRS])
def test_pair_meets_wcag_aa(foreground: str, background: str) -> None:
    assert _contrast(foreground, background) >= _AA_MINIMUM
