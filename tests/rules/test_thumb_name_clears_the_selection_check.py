"""A file name at the top of a tile starts after the selection check (#1215).

On a tile with a chip at the bottom the name moves to the top, where the check sits; it is padded past the
check, so the check never hides its first letters.
"""

import re
from pathlib import Path

CSS = Path(__file__).resolve().parents[2] / "src" / "continuous_learning" / "web" / "static" / "css"
MOVED = re.compile(r"\.thumb\.([\w-]+) \.thumb-name \{ inset-block: 0 auto;")
TOP_PLACED = ("has-suggestion", "is-reference", "is-labeled", "has-marks")


def test_every_tile_that_moves_the_name_to_the_top_pads_it_past_the_check():
    data = (CSS / "data.css").read_text(encoding="utf-8")
    rule = re.search(r"\.thumb:has\(\.thumb-check\):is\(([^)]*)\) \.thumb-name \{([^}]*)\}", data)
    assert rule, "no padding rule for the top-placed name"
    assert set(TOP_PLACED) <= {name.strip(" .") for name in rule.group(1).split(",")}
    assert "var(--thumb-check-size)" in rule.group(2)
    moved = set()
    for path in CSS.glob("*.css"):
        moved |= set(MOVED.findall(path.read_text(encoding="utf-8")))
    assert moved <= set(TOP_PLACED), f"a new top-placed name: {moved - set(TOP_PLACED)}"


def test_the_check_and_the_padding_share_one_size():
    data = (CSS / "data.css").read_text(encoding="utf-8")
    check = data[data.index(".thumb-check {") :]
    assert "inline-size: var(--thumb-check-size);" in check[: check.index("}")]
