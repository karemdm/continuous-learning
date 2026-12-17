# ruff: noqa: E501 (lines of JavaScript)
import json

from tests.continuous_learning.web.page_helpers import needs_node, node_json, node_run

from continuous_learning.data.media.image_records import EXTENSIONS

MODULE = ("components", "dropped-files.js")


@needs_node
def test_the_scripts_know_the_same_image_extensions_as_the_server():
    assert tuple(node_json(MODULE, "IMAGE_EXTENSIONS", "IMAGE_EXTENSIONS")) == EXTENSIONS


@needs_node
def test_a_dropped_folder_sends_its_images_with_their_paths_and_counts_the_rest():
    found = node_run(
        MODULE,
        """
        const file = (name) => ({ name });
        const entry = (name) => ({ isDirectory: false, name, file: (done) => done(file(name)) });
        const folder = (name, children) => {
          let given = false;
          return { isDirectory: true, name, createReader: () => ({ readEntries: (done) => { done(given ? [] : children); given = true; } }) };
        };
        const tree = folder("Imgs", [entry("a.JPG"), entry("notes.txt"), folder("sub", [entry("b.webp"), entry("c.gif")])]);
        const loose = file("readme.md");
        const transfer = {
          items: [
            { kind: "file", webkitGetAsEntry: () => tree },
            { kind: "file", webkitGetAsEntry: () => null, getAsFile: () => loose },
            { kind: "string" },
          ],
          files: [],
        };
        const found = await mod.filesFromDrop(transfer);
        return {
          names: found.files.map((one) => mod.pathOf(one)), skipped: found.skipped,
          files: [mod.hasFiles({ types: ["Files"] }), mod.hasFiles({ types: ["text/plain"] }), mod.hasFiles(null)],
        };
        """,
    )
    # a loose file is always sent, so the server can say why it refuses it
    assert found["names"] == ["readme.md", "Imgs/a.JPG", "Imgs/sub/b.webp"]
    assert found["skipped"] == 2 and found["files"] == [True, False, False]


@needs_node
def test_only_a_file_that_shares_its_name_with_another_may_be_a_mask():
    def holds(*names):
        files = ", ".join(json.dumps({"name": name}) for name in names)
        return node_json(MODULE, "mayHoldMasks", f"mayHoldMasks([{files}])")

    assert not holds("a.jpg", "b.png", "c.tif")  # photos only
    assert holds("a.jpg", "a.png") and holds("Part0.jpg", "Part0_label.bmp") and holds("x.JPG", "x_MASK.PNG")
    assert not holds("a_mask.jpg", "a.jpg")  # a JPEG is never a mask
