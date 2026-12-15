from tests.continuous_learning.web.page_helpers import needs_node, node_json


@needs_node
def test_the_search_by_text_starts_with_the_kept_backbone_and_says_where_it_stands():
    # issue #1331: the backbone kept for the project wins while it is offered, else the default of the server
    options = '[{component: "siglip2"}, {component: "pe"}, {component: "tips"}]'
    picked = node_json(
        ("components", "text-search-state.js"),
        "pickBackbone",
        f'[pickBackbone({options}, "pe", "siglip2"), pickBackbone({options}, "gone", "tips"), '
        f"pickBackbone({options}, null, null), pickBackbone([], null, null)]",
    )
    assert picked == ["pe", "tips", "siglip2", None]
    code = """[
      preparationHint({images: 20, embedded: 20, download_bytes: 0}),
      preparationHint({images: 20, embedded: 5, download_bytes: 0}),
      preparationHint({images: 20, embedded: 0, download_bytes: 9}),
      preparationHint({images: 0, embedded: 0, download_bytes: 9}),
      jobLine({state: "queued", progress: {done: 0, total: 0}}).key,
      jobLine({state: "running", progress: {done: 4, total: 20, unit: "items", phase: "embed"}}),
      jobLine({state: "running", progress: {done: 9, total: 90, unit: "bytes", phase: "download"}}).key,
      jobLine({state: "running", progress: {done: 0, total: 1, phase: "encode_text"}}).key,
      answerLine({ready: false, reason: "no_images"}).key,
      answerLine({ready: false, reason: "not_embedded"}).key,
      answerLine({ready: true, reason: null}),
      endLine(null).key, endLine({state: "cancelled"}).key, endLine({state: "failed"}).key,
      endLine({state: "done"}),
      backboneName({component: "pe", name: {pt: "PE pt", en: "PE"}}, "pt"),
      backboneName({component: "x"}, "en")
    ]"""
    names = "pickBackbone, preparationHint, jobLine, answerLine, endLine, backboneName"
    found = node_json(("components", "text-search-state.js"), names, code)
    assert found[0] is None and found[3] is None
    assert found[1] == {"key": "ui.text_search.hint_embed", "values": {"count": 15}}
    assert found[2]["key"] == "ui.text_search.hint_download"
    assert found[4] == "ui.text_search.queued"
    assert found[5]["key"] == "ui.text_search.step_embed_count"
    assert (found[5]["done"], found[5]["total"]) == (4, 20)
    assert found[6:8] == ["ui.text_search.step_download", "ui.text_search.step_encode"]
    assert found[8:11] == ["ui.text_search.no_images", "ui.text_search.not_ready", None]
    assert found[11:15] == [
        "ui.text_search.still_running",
        "ui.text_search.cancelled",
        "ui.text_search.failed",
        None,
    ]
    assert found[15:] == ["PE pt", "x"]
