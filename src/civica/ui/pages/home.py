"""Home page. This is what a signed-in user sees."""

import logging

from nicegui import ui

from civica.ui.auth import HOME_PATH, LOGIN_PATH, MASTERY_PATH, current_user, log_out
from civica.ui.deps import AppDeps
from civica.ui.intro import build_intro_dialog_button
from civica.ui.pages import coach
from civica.ui.theme import HEADER_CLASSES, apply_page_background

logger = logging.getLogger(__name__)


def register(deps: AppDeps) -> None:
    """Define the home page route and content."""

    @ui.page(HOME_PATH)
    async def home_page() -> None:
        user = current_user()
        if user is None:
            ui.navigate.to(LOGIN_PATH)
            return

        apply_page_background()
        with ui.header().classes(f"items-center justify-between {HEADER_CLASSES}"):
            ui.label(f"Signed in as {user.username}")
            with ui.row().classes("items-center"):
                build_intro_dialog_button()
                with (
                    ui.button(icon="insights", on_click=lambda: ui.navigate.to(MASTERY_PATH))
                    .props("flat round color=white")
                    .mark("mastery-open")
                ):
                    ui.tooltip("Mastery")
                quick_actions = ui.row().classes("items-center no-wrap")
                ui.button("Log out", on_click=lambda: log_out(user.user_id, logger)).props("flat color=white").mark("logout")
        await coach.render(deps, user.user_id, quick_actions)
