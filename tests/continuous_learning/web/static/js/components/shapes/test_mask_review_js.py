from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "shapes", "mask-review.js")

SETUP = """
const ctx = { createImageData: (w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }), putImageData() {} };
Element.prototype.getContext = () => ctx;
const host = document.createElement("div");
const review = mod.createMaskReview({
  host, projectId: "p1", type: "segmentation", session: {},
  classOf: (id) => ({ id, name: id, color: "#f00" }),
  imageId: () => "img1", onChange() {}, onSaved() {}, onChanged() {}, announce() {},
});
"""


@needs_node
def test_the_review_of_masks_has_the_face_of_the_review_of_boxes():
    found = dom_run(
        MODULE,
        SETUP
        + """
        const names = ["accept", "reject", "undo", "selected", "walk", "setEditing", "editing",
          "setThreshold", "setLevels", "list", "setImage", "acceptRegion", "pickAt", "refresh"];
        return [names.filter((name) => !(name in review)), Object.values(review).every(
          (value) => typeof value === "function")];
        """,
    )
    assert found == [[], True]


@needs_node
def test_the_review_draws_on_its_own_surface_inside_the_layer_and_starts_without_a_selection():
    found = dom_run(
        MODULE,
        SETUP
        + """
        return [host.children.length, host.children[0].className, review.selected?.() ?? null];
        """,
    )
    assert found == [1, "sg-surface", None]
