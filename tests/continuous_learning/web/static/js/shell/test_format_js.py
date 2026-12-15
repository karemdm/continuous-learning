from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static


@needs_node
def test_a_report_names_the_folder_and_not_its_whole_path():
    windows = r'folderName("C:\\Users\\you\\MT_Crack")'
    expression = f'[{windows}, folderName("/home/you/MT_Crack/"), folderName("/"), folderName(null)]'
    assert node_json(("shell", "format.js"), "folderName", expression) == ["MT_Crack", "MT_Crack", "/", ""]


def test_the_zoom_follows_the_language_of_the_interface():
    # the zoom used the language of the browser: 2,5× in the English interface of a Portuguese browser
    assert node_json(("shell", "format.js"), "formatZoom", "formatZoom(2.5)") == "2.5×"
    for path in (("boxes", "box-paint.js"), ("label", "label-paint.js")):
        painted = read_static("js", "components", *path)
        assert "formatZoom(zoom)" in painted and "Intl.NumberFormat(undefined" not in painted
    assert 'name === "gamma" ? formatDecimal(value, 2)' in read_static("js", "components", "image-tune.js")


@needs_node
def test_a_list_joins_its_names_with_and_or_or_as_the_language_writes_it():
    expression = 'formatList(["A", "B", "C"], "disjunction") + "|" + formatList(["A", "B"])'
    assert node_json(("shell", "format.js"), "formatList", expression) == "A, B, or C|A and B"
    hint = read_static("js", "components", "data", "data-paint.js")
    assert '.chip`)), "disjunction")' in hint and 'join(", ")' not in hint
