"""At 320 px the auto-learn line wraps and the bottom bar labels wrap instead of being cut (issue #1178)."""

from pathlib import Path

CSS = Path(__file__).resolve().parents[2] / "src" / "continuous_learning" / "web" / "static" / "css"


def test_the_auto_learn_button_wraps_on_a_phone():
    text = (CSS / "label-side.css").read_text(encoding="utf-8")
    phone = text[text.index("@media (max-width: 767px)") :]
    assert "white-space: normal" in phone.split("}")[2]


def test_the_bottom_bar_labels_wrap_and_have_no_ellipsis():
    text = (CSS / "shell.css").read_text(encoding="utf-8")
    line = next(row for row in text.splitlines() if row.strip().startswith(".bottombar .nav-item span"))
    assert "text-overflow" not in line and "nowrap" not in line and "overflow-wrap: anywhere" in line
