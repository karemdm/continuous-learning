import re

from tests.continuous_learning.web.page_helpers import ASSET, read_static

from continuous_learning.web.pages import STATIC_DIR


def test_every_file_the_page_loads_is_served(client):
    paths = set(ASSET.findall(client.get("/").text))
    assert {"/static/css/tokens.css", "/static/css/app.css"} <= paths
    assert any(path.startswith("/static/v/") and path.endswith("/js/main.js") for path in paths)
    for path in paths:
        assert client.get(path).status_code == 200, path


def test_every_control_of_a_grid_toolbar_row_shares_one_height_token():
    """Segments, chips, selects and buttons of one toolbar row had four heights."""
    tokens = read_static("css", "tokens.css")
    assert "--control-row: var(--control-md);" in tokens
    assert tokens.count("--control-row: var(--hit-min);") == 2  # touch and under 768 px
    learn = read_static("css", "label-learn.css")
    for rule in (
        ".segmented > .review-segment { min-block-size: calc(var(--control-row) - 2px); }",
        ".segmented.review-segments { min-block-size: var(--control-row); }",
        ".review-row .btn-sm { min-block-size: var(--control-row); }",
        ".review-statuses .chip-status { min-block-size: var(--control-row); }",
    ):
        assert rule in learn, rule
    side = read_static("css", "label-side.css")
    for rule in (
        ".review-levels .chip-level { min-block-size: var(--control-row); }",
        ".review-order-select { min-block-size: var(--control-row);",
    ):
        assert rule in side, rule
    assert "min-block-size: 44px" not in learn[learn.index("@media (pointer: coarse) {") :].split("}\n}")[0]
    data = read_static("css", "data.css")
    for rule in (
        ".library-bar .segmented { min-block-size: var(--control-row); }",
        ".library-bar .segmented > button { min-block-size: calc(var(--control-row) - 2px);",
        ".library-bar .btn-sm { min-block-size: var(--control-row); }",
        ".library-bar .scope-field .input { min-block-size: var(--control-row);",
        ".library-bar .image-search .input { inline-size: 100%; min-block-size: var(--control-row);",
    ):
        assert rule in data, rule
    # the Classes page form shares the class name: its margins moved the "+ Class" button off the row centre
    assert ".class-filter .class-add { flex: none; margin: 0;" in read_static("css", "projects.css")


def test_the_scales_of_the_tokens_follow_the_design_system():
    css = re.sub(
        r"/\*.*?\*/", "", (STATIC_DIR / "css" / "tokens.css").read_text(encoding="utf-8"), flags=re.S
    )
    tokens: dict[str, str] = {}
    for name, value in re.findall(r"(--[\w-]+):\s*([^;]+);", css):
        tokens.setdefault(name, value)  # the first value is the desktop one; media queries override it later
    # type: 11, 12, 13, 14, 16, 20 and 24 px on a 16 px rem; the body is 14 px
    sizes = {
        name: float(tokens[f"--text-{name}"].removesuffix("rem")) * 16
        for name in ("xs", "sm", "base", "md", "lg", "xl", "2xl")
    }
    assert list(sizes.values()) == [11, 12, 13, 14, 16, 20, 24]
    assert "font: var(--text-md)" in (STATIC_DIR / "css" / "app.css").read_text(encoding="utf-8")
    # space: a 4 px scale
    steps = {"0_5": 2, "1": 4, "1_5": 6, "2": 8, "3": 12, "4": 16, "5": 20, "6": 24, "8": 32, "12": 48}
    assert {key: float(tokens[f"--space-{key}"].removesuffix("rem")) * 16 for key in steps} == steps
    # radii: 3 badges, 4 controls, 6 cards, 8 dialogs
    assert [tokens[f"--radius-{name}"] for name in ("xs", "sm", "md", "lg")] == ["3px", "4px", "6px", "8px"]
    # control heights: 28, 32 and 36 px with a mouse
    assert [tokens[f"--control-{name}"] for name in ("sm", "md", "lg")] == ["28px", "32px", "36px"]
    assert re.search(r"--control-md:\s*40px[^}]*--hit-min:\s*44px", css), (
        "touch: 40 px controls, 44 px hit area"
    )
    # only what floats has a shadow
    assert tokens["--elev-0"] == "none" and all(f"--elev-{n}" in tokens for n in (1, 2, 3))
    app = (STATIC_DIR / "css" / "app.css").read_text(encoding="utf-8")
    assert re.search(r"\.card\s*\{[^}]*border: 1px solid var\(--border\)", app, re.S)
    assert not re.search(r"\.card\s*\{[^}]*box-shadow", app, re.S)


def test_the_chart_series_have_eight_colours_with_a_light_and_a_dark_step():
    tokens = read_static("css", "tokens.css")
    found = re.findall(r"--series-(\d): light-dark\(#[0-9a-f]{6}, #[0-9a-f]{6}\);", tokens)
    assert found == [str(index) for index in range(1, 9)]
