from tests.continuous_learning.web.page_helpers import needs_node, node_run


@needs_node
def test_a_copied_polygon_and_box_are_fresh_objects_of_the_person_and_a_mask_is_read_from_its_png():
    script = """
    const urls = [];
    const s = {
      base: "/api/p/seg",
      editor: {
        readMask: async (url) => {
          urls.push(url);
          return url.includes("bad") ? null : { bits: { key: 1 }, bbox: [0, 0, 1, 1], area: 0.5 };
        },
      },
    };
    const points = [[0.1, 0.1], [0.4, 0.1], [0.2, 0.5]];
    const holes = [[[0.15, 0.15], [0.2, 0.15], [0.17, 0.2]]];
    const bbox = [0.1, 0.1, 0.3, 0.4];
    const polygon = { id: "p1", kind: "polygon", class_id: "c1", points, holes, bbox, source: "model" };
    const box = { id: "b1", class_id: "c2", bbox: [0.1, 0.2, 0.3, 0.4], source: "accepted", track: 5 };
    box.interpolated = true;
    const mask = { id: "m1", kind: "mask", class_id: "c1", bbox: [0, 0, 1, 1], source: "model", png: "x" };
    const bad = { id: "bad", kind: "mask", class_id: "c1", bbox: [0, 0, 1, 1], source: "human" };
    const out = await mod.copiedItems(s, { id: "img 1" }, [polygon, box, mask, bad]);
    out[0].points[0][0] = 9;
    out[0].holes[0][0][0] = 9;
    return { out, urls, sourceKept: [polygon.points[0][0], polygon.holes[0][0][0]] };
    """
    shown = node_run(("components", "boxes", "box-copy-items.js"), script)
    polygon, box, mask = shown["out"]
    assert shown["out"][0]["points"][0][0] == 9 and shown["sourceKept"] == [
        0.1,
        0.15,
    ]  # the rings are not shared
    assert all(item["source"] == "human" and "id" not in item for item in (polygon, box, mask))
    assert (polygon["kind"], polygon["class_id"], polygon["bbox"]) == ("polygon", "c1", [0.1, 0.1, 0.3, 0.4])
    assert "kind" not in box and box["class_id"] == "c2"
    assert box["track"] == 5 and "interpolated" not in box  # the same object, drawn by the person
    assert mask["kind"] == "mask" and mask["bits"] == {"key": 1} and "png" not in mask
    assert len(shown["out"]) == 3  # the mask that cannot be read is left out
    assert shown["urls"] == [
        "/api/p/seg/labels/img%201/masks/m1.png",
        "/api/p/seg/labels/img%201/masks/bad.png",
    ]
