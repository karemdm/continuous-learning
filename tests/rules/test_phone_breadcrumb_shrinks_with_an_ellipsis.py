"""On a phone the breadcrumb list may shrink below the project name, so it ends with an ellipsis (#1177)."""

import re
from pathlib import Path

CSS = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "continuous_learning"
    / "web"
    / "static"
    / "css"
    / "shell.css"
)


def test_the_breadcrumb_list_can_shrink_inside_the_phone_rules():
    text = CSS.read_text(encoding="utf-8")
    phone = text[text.index("@media (max-width: 767px)") :]
    assert re.search(r"\.breadcrumb ol \{ min-inline-size: 0; \}", phone)
