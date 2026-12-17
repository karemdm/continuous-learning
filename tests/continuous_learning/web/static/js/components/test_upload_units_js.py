from tests.continuous_learning.web.page_helpers import needs_node, node_json

from continuous_learning.data.media import masks


@needs_node
def test_the_upload_grouping_knows_the_same_mask_rules_as_the_server():
    """Each mask ending, extension and folder of the server keeps a mask with its photo in one unit."""
    paths = ["a.jpg"]
    for number, suffix in enumerate(masks.MASK_SUFFIXES):
        paths += [f"s{number}.jpg", f"s{number}{suffix}.png"]
    for extension in sorted(masks.MASK_EXTENSIONS):
        paths += [f"e{extension[1:]}.jpg", f"e{extension[1:]}_mask{extension}"]
    for mask_folder in sorted(masks.MASK_FOLDERS):
        for image_folder in masks.IMAGE_FOLDERS:
            folder = f"{mask_folder}{image_folder}"
            paths += [f"{folder}/{image_folder}/x.jpg", f"{folder}/{mask_folder}/x.png"]
    paths.append("lone_mask.jpg")  # not a mask extension: never paired
    units = node_json(("components", "upload-units.js"), "groupUnits", f"groupUnits({paths!r})")
    pairs = [[paths[i] for i in unit] for unit in units]
    assert pairs[0] == ["a.jpg"] and pairs[-1] == ["lone_mask.jpg"]
    assert all(len(unit) == 2 for unit in pairs[1:-1]) and len(pairs) == (len(paths) - 2) // 2 + 2
