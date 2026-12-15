import json
import re

from tests.continuous_learning.web.page_helpers import needs_node, node_json

from continuous_learning.data.media.image_records import EXTENSIONS
from continuous_learning.web.pages import STATIC_DIR


def test_the_scripts_know_the_same_image_extensions_as_the_server():
    script = (STATIC_DIR / "js" / "components" / "dropped-files.js").read_text(encoding="utf-8")
    listed = re.search(r"IMAGE_EXTENSIONS = \[([^\]]+)\]", script)
    assert listed is not None
    assert tuple(re.findall(r'"([^"]+)"', listed.group(1))) == EXTENSIONS


@needs_node
def test_only_a_file_that_shares_its_name_with_another_may_be_a_mask():
    def holds(*names):
        files = ", ".join(json.dumps({"name": name}) for name in names)
        return node_json(("components", "dropped-files.js"), "mayHoldMasks", f"mayHoldMasks([{files}])")

    assert not holds("a.jpg", "b.png", "c.tif")  # photos only
    assert holds("a.jpg", "a.png") and holds("Part0.jpg", "Part0_label.bmp") and holds("x.JPG", "x_MASK.PNG")
    assert not holds("a_mask.jpg", "a.jpg")  # a JPEG is never a mask
