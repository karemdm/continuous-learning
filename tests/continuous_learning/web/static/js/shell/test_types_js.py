from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

from continuous_learning.projects.project_models import KNOWN_TYPES
from continuous_learning.projects.type_specs import TYPE_SPECS

MODULE = ("shell", "types.js")
# The traits of the server table behind BOX_TYPES, SHAPE_TYPES, MASK_TYPES and LEARN_TYPES, in that order.
TRAITS = (
    lambda spec: spec.label == "boxes",
    lambda spec: spec.label == "shapes",
    lambda spec: spec.masks,
    lambda spec: spec.trains == "learn",
)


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


@needs_node
def test_the_traits_of_the_types_are_the_table_of_the_server():
    traits = dom_run(
        MODULE,
        """
        const ids = (set) => [...set].sort();
        const sets = [mod.BOX_TYPES, mod.SHAPE_TYPES, mod.MASK_TYPES, mod.LEARN_TYPES];
        return [mod.KNOWN_TYPES, ...sets.map(ids)];
        """,
    )
    kept = [sorted(kind for kind, spec in TYPE_SPECS.items() if test(spec)) for test in TRAITS]
    assert traits == [list(KNOWN_TYPES), *kept]


@needs_node
def test_the_type_constants_are_the_ids_of_the_server():
    names = dom_run(
        MODULE,
        "return [mod.CLASSIFICATION, mod.DETECTION, mod.SEGMENTATION, mod.ANOMALY];",
    )
    assert names == list(KNOWN_TYPES)


@needs_node
def test_reads_of_the_types_of_a_project_share_one_request_while_it_waits_for_its_answer():
    seen = dom_run(
        MODULE,
        """
        const urls = [];
        let n = 0;
        globalThis.fetch = async (url) => {
          urls.push(String(url));
          n += 1;
          const body = { types: [{ id: `t${n}`, classes: [] }] };
          return { ok: true, status: 200, json: async () => body, headers: new Headers() };
        };
        const [first, second] = await Promise.all([mod.loadTypes("p1"), mod.loadTypes("p1")]);
        const later = await mod.loadTypes("p1");
        return { ids: [first[0].id, second[0].id, later[0].id], urls };
        """,
    )
    assert seen == {"ids": ["t1", "t1", "t2"], "urls": ["/api/projects/p1/types"] * 2}


@needs_node
def test_the_import_of_labeled_images_is_named_after_the_label_of_the_type():
    keys = dom_run(
        MODULE,
        """
        const types = ["classification", "anomaly", "detection", "segmentation"];
        return types.map((type) => mod.labeledImportKey(type));
        """,
    )
    assert keys == ["ui.labeled.entry", "ui.labeled.entry", "ui.boximport.entry", "ui.shapeimport.entry"]
