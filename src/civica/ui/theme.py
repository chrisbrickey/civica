"""web app color scheme"""

from typing import Final

from nicegui import app, ui

PAGE: Final = "#edf1f7"
CARD: Final = "#ffffff"
TEXT: Final = "#14213d"
MUTED_TEXT: Final = "#56617a"
HEADER: Final = "#1b2a4e"
HEADER_TEXT: Final = "#ffffff"
PRIMARY: Final = "#2d4a8a"
ON_PRIMARY: Final = "#ffffff"
LEARNER_BUBBLE: Final = "#dfe5ef"
LESSON_BUBBLE: Final = "#d5e3f6"
BUBBLE_TEXT: Final = "#14213d"
QUIZ_OUTLINE: Final = "#7f9fd4"
RING_TRACK: Final = "#e3e8f0"
MASTERED_RING: Final = "#0f7a6c"
MASTERED_TEXT: Final = "#0b5148"
ON_TRACK_RING: Final = "#2d4a8a"
ON_TRACK_TEXT: Final = "#1b2f5c"
NEEDS_WORK_RING: Final = "#c55a1a"
NEEDS_WORK_TEXT: Final = "#8f3c0c"
NOT_STARTED_RING: Final = "#9aa3b5"
NOT_STARTED_TEXT: Final = "#4a5368"

# Quasar palette names, usable in `color=`, `bg-<name>` and `text-<name>`.
PAGE_NAME: Final = "page"
INK_NAME: Final = "ink"
MUTED_NAME: Final = "muted"
HEADER_NAME: Final = "header"
HEADER_TEXT_NAME: Final = "header-text"
RING_TRACK_NAME: Final = "ring-track"
MASTERED_RING_NAME: Final = "mastered"
MASTERED_TEXT_NAME: Final = "mastered-text"
ON_TRACK_RING_NAME: Final = "on-track"
ON_TRACK_TEXT_NAME: Final = "on-track-text"
NEEDS_WORK_RING_NAME: Final = "needs-work"
NEEDS_WORK_TEXT_NAME: Final = "needs-work-text"
NOT_STARTED_RING_NAME: Final = "not-started"
NOT_STARTED_TEXT_NAME: Final = "not-started-text"

HEADER_CLASSES: Final = f"civica-header bg-{HEADER_NAME} text-{HEADER_TEXT_NAME}"
MUTED_TEXT_CLASS: Final = f"text-{MUTED_NAME}"
_PAGE_CLASSES: Final = f"bg-{PAGE_NAME} text-{INK_NAME}"

_CUSTOM_COLORS: Final[dict[str, str]] = {
    PAGE_NAME: PAGE,
    INK_NAME: TEXT,
    MUTED_NAME: MUTED_TEXT,
    HEADER_NAME: HEADER,
    HEADER_TEXT_NAME: HEADER_TEXT,
    RING_TRACK_NAME: RING_TRACK,
    MASTERED_RING_NAME: MASTERED_RING,
    MASTERED_TEXT_NAME: MASTERED_TEXT,
    ON_TRACK_RING_NAME: ON_TRACK_RING,
    ON_TRACK_TEXT_NAME: ON_TRACK_TEXT,
    NEEDS_WORK_RING_NAME: NEEDS_WORK_RING,
    NEEDS_WORK_TEXT_NAME: NEEDS_WORK_TEXT,
    NOT_STARTED_RING_NAME: NOT_STARTED_RING,
    NOT_STARTED_TEXT_NAME: NOT_STARTED_TEXT,
}

# The one size lever: body text as a percent of the browser default (16px). Our sizes are in rem, so they all follow it.
BASE_TEXT_PERCENT: Final = 87.5

# Base text size and the slim header, shared by every page. Quasar's caption is 0.75rem, too small at this base.
_SHARED_CSS: Final = f"""
html {{ font-size: {BASE_TEXT_PERCENT}%; }}
body {{ font-size: 1rem; }}
.q-field__native, .q-field__input {{ font-size: 1rem; }}
.text-caption {{ font-size: 0.85rem; }}
.civica-header {{ padding: 0.5rem 1rem; min-height: 0; font-size: 1.1rem; font-weight: 500; }}
.civica-header .q-btn {{ font-size: 1.05rem; font-weight: 700; padding: 0.25rem 0.6rem; }}
.civica-header .q-btn:not(.q-btn--flat) {{ border-radius: 6px; padding: 0.25rem 1.05rem; }}
.civica-header .q-btn .q-icon {{ font-size: 1.6rem; }}
"""


def apply_theme() -> None:
    """Set the app-wide Quasar colors and shared text sizes once."""
    app.colors(primary=PRIMARY, **_CUSTOM_COLORS)
    ui.add_css(_SHARED_CSS, shared=True)


def apply_page_background() -> None:
    """Give the current page the theme's background and text color."""
    ui.query("body").classes(_PAGE_CLASSES)
