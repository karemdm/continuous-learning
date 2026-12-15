import json

from tests.continuous_learning.web.page_helpers import read_static

from continuous_learning.web.pages import STATIC_DIR


def test_the_help_button_opens_help_about_the_screen_and_not_only_the_shortcuts(client):
    # issue #1145: "?" only listed the shortcuts, so a first-time user found no help
    page = client.get("/").text
    button = page[page.index('id="help-button"') : page.index("</button>", page.index('id="help-button"'))]
    assert "ui.help.title" in button and "ui.hotkeys.title" not in button
    topbar = read_static("js", "shell", "topbar.js")
    assert 'getElementById("help-button").addEventListener("click", showHelp)' in topbar
    help_dialog = read_static("js", "shell", "help-dialog.js")
    assert "ui.help.screen.${screen}.what" in help_dialog and "ui.help.screen.${screen}.do" in help_dialog
    assert "showShortcuts()" in help_dialog and 'addEventListener("cl:language"' in help_dialog
    assert ".topbar-help { display: none; }" not in read_static("css", "shell.css")  # phones get help too
    screens = ("projects", "app_settings", "overview", "data", "label", "models", "evaluate", "settings")
    steps = ("data", "label", "learn", "review", "evaluate")
    for language in ("en", "pt"):
        texts = json.loads((STATIC_DIR.parents[1] / "i18n" / f"{language}.json").read_text(encoding="utf-8"))
        assert all(texts[f"ui.help.screen.{screen}.{part}"] for screen in screens for part in ("what", "do"))
        assert all(texts[f"ui.help.loop.{step}"] for step in steps)
