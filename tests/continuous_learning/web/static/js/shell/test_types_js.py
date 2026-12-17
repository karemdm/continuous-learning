from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("shell", "types.js")


@needs_node
def test_the_mask_option_follows_the_types_of_the_project_not_the_one_on_view():
    """Detection first in a project that also has Segmentation still offers the masks."""
    offered = dom_run(
        MODULE,
        """
        const of = (type, ids) => mod.offersMasks({ type, typeList: ids?.map((id) => ({ id })) });
        return [
          of("detection", ["detection", "segmentation"]),
          of("detection", ["classification", "anomaly"]),
          of("detection", ["detection", "classification"]),
          of("segmentation"),
          of("classification"),
          of("detection", []),
        ];
        """,
    )
    assert offered == [True, True, False, True, False, False]


@needs_node
def test_a_type_of_boxes_or_of_shapes_is_an_object_type():
    kinds = dom_run(
        MODULE,
        """
        return ["detection", "segmentation", "classification", "anomaly"].map(mod.isObjectType);
        """,
    )
    assert kinds == [True, True, False, False]
