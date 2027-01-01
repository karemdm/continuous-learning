# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.page_helpers import needs_node, node_run

from continuous_learning.web.pages import STATIC_DIR

MODULE = ("components", "shapes", "mask-tools.js")
PIXELS_URL = json.dumps(STATIC_DIR.joinpath("js", "components", "shapes", "mask-pixels.js").as_uri())


@needs_node
def test_merge_bits_joins_every_mask_and_gives_null_for_none():
    script = f"""
    const {{ bitsFrom, workSize }} = await import({PIXELS_URL});
    const grid = workSize(10, 10);
    const square = (x, y) => bitsFrom(new Uint8Array([1, 1, 1, 1]), {{ x, y, w: 2, h: 2 }}, grid);
    const joined = mod.mergeBits([square(0, 0), square(1, 1), square(6, 6)]);
    return [joined.count, [joined.x, joined.y, joined.w, joined.h], mod.mergeBits([])];
    """
    assert node_run(MODULE, script) == [11, [0, 0, 8, 8], None]
