from tests.continuous_learning.web.page_helpers import listed

from continuous_learning.data.media import masks
from continuous_learning.web.pages import STATIC_DIR


def test_the_upload_grouping_knows_the_same_mask_rules_as_the_server():
    script = (STATIC_DIR / "js" / "components" / "upload-units.js").read_text(encoding="utf-8")
    assert set(listed(script, "MASK_EXTENSIONS")) == masks.MASK_EXTENSIONS
    assert listed(script, "MASK_SUFFIXES") == masks.MASK_SUFFIXES
    assert set(listed(script, "MASK_FOLDERS")) == masks.MASK_FOLDERS
    assert listed(script, "IMAGE_FOLDERS") == masks.IMAGE_FOLDERS
