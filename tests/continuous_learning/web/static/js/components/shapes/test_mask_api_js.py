from tests.continuous_learning.web.page_helpers import needs_node, node_run


@needs_node
def test_the_editor_reads_a_stored_mask_onto_the_grid_of_the_image_on_screen():
    script = """
    const grid = { width: 100, height: 50 };
    const bits = { x: 10, y: 5, w: 20, h: 10, count: 100, grid };
    const api = mod.masksApi({ layer: { decode: async (url) => (url === "ok" ? bits : null) } });
    const found = await api.readMask("ok");
    return [found.bits === bits, found.bbox, found.area, await api.readMask("gone")];
    """
    assert node_run(("components", "shapes", "mask-api.js"), script) == [
        True,
        [0.1, 0.1, 0.2, 0.2],
        0.02,
        None,
    ]
