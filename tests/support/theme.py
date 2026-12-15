"""Color lookups on what the web app ships to the browser."""

import re
from typing import Final

from nicegui import core, ui
from nicegui.client import Client
from nicegui.elements.query import QueryElement
from nicegui.testing import User

# Quasar's built-in color names that need no brand entry.
_BUILT_IN: Final[dict[str, str]] = {"white": "#ffffff", "black": "#000000"}
_BACKGROUND_STYLES: Final = ("background-color", "background")
_TEXT_STYLE: Final = "color"
_BODY_BACKGROUND_RULE: Final = re.compile(r"body\s*\{[^}]*background(?:-color)?\s*:\s*(#[0-9a-fA-F]{6})")


def brand_colors() -> dict[str, str]:
    """The app-wide Quasar colors, by name, as lowercase hex."""
    brand: dict[str, str] = core.app.config.quasar_config["brand"]
    return {name: value.lower() for name, value in brand.items()}


def resolve(color: object) -> str | None:
    """The hex a color name or hex stands for, or None when the app does not define it."""
    if not isinstance(color, str):
        return None
    if color.startswith("#"):
        return color.lower()
    return _BUILT_IN.get(color) or brand_colors().get(color)


def _class_color(classes: list[str], prefix: str) -> str | None:
    for name in classes:
        if name.startswith(prefix):
            found = resolve(name.removeprefix(prefix))
            if found is not None:
                return found
    return None


def _background_of(style: dict[str, str], classes: list[str]) -> str | None:
    for key in _BACKGROUND_STYLES:
        if key in style:
            return resolve(style[key].strip())
    return _class_color(classes, "bg-")


def background(element: ui.element) -> str | None:
    """The background an element sets through its style or a `bg-` class."""
    return _background_of(dict(element.style), list(element.classes))


def text_color(element: ui.element) -> str | None:
    """The text color an element sets through its style or a `text-` class."""
    if _TEXT_STYLE in element.style:
        return resolve(element.style[_TEXT_STYLE].strip())
    return _class_color(list(element.classes), "text-")


def button_text_color(button: ui.element) -> str | None:
    """The text color of a button: `text-color`, else `color` (which is the text color of a flat button)."""
    return resolve(button.props.get("text-color", button.props.get("color")))


def button_fill(button: ui.element) -> str | None:
    """The fill of a solid button (its `color`), or None for a flat or outlined button."""
    if button.props.get("flat") or button.props.get("outline"):
        return None
    return resolve(button.props.get("color"))


def header(user: User) -> ui.element:
    return next(iter(user.find(kind=ui.header).elements))


def _client(user: User) -> Client:
    assert user.client is not None, "open a page first"
    return user.client


def shipped_css(user: User) -> str:
    """Everything the open page adds to its head (styles and scripts), lowercased."""
    return _client(user).head_html.lower()


def page_background(user: User) -> str | None:
    """The page background, set on the body by a query or by a body rule in the page's CSS."""
    for element in _client(user).elements.values():
        if isinstance(element, QueryElement) and element.props["selector"] == "body":
            found = _background_of(element.props["style"], element.props["classes"])
            if found is not None:
                return found
    match = _BODY_BACKGROUND_RULE.search(shipped_css(user))
    return match.group(1).lower() if match else None


def declared_rem(user: User, selector: str, prop: str) -> float | None:
    """The last rem value the page's CSS declares for a property in a rule for this exact selector."""
    selector_pattern = r"\s+".join(re.escape(part) for part in selector.lower().split())
    rule = re.compile(rf"(?:^|[{{}},])\s*{selector_pattern}\s*(?:,[^{{]*)?\{{[^}}]*?{re.escape(prop)}\s*:\s*([\d.]+)rem")
    # add_css ships its CSS as a JSON string, so line breaks arrive as a literal backslash-n.
    found = rule.findall(shipped_css(user).replace("\\n", "\n"))
    return float(found[-1]) if found else None
