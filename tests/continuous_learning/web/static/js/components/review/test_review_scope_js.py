from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static


@needs_node
def test_a_segment_of_the_review_filters_the_classes_and_a_labeled_state_is_a_status():
    expression = (
        "[segmentFilter({classIds: ['a'], includeHeld: true, order: 'useful'}, 'review', 'low'),"
        " segmentFilter({classIds: [], includeHeld: false, order: 'default'}, 'labeled', null, 'complete')]"
    )
    result = node_json(("components", "review", "review-scope.js"), "segmentFilter", expression)
    assert result == [
        {"kind": "review", "classIds": ["a"], "level": "low", "includeReference": True, "order": "useful"},
        {"kind": "status", "classIds": [], "status": ["complete"], "includeReference": False},
    ]


@needs_node
def test_open_in_label_of_the_viewer_opens_that_image_among_every_image_of_the_project():
    first, review, image, none, kept, walk, issues = node_json(
        ("components", "review", "review-scope.js"),
        "askedFilter, reviewSegment, askedImage",
        "[askedFilter({classIds: []}, {segment: null, level: null}).kind,"
        ' ["status", "all", "class", "issues", "review"].map((kind) => reviewSegment({kind}))'
        '   .concat([reviewSegment({kind: "status", status: ["in_progress"]})]),'
        ' askedImage({segment: null, imageId: "i1"}), askedImage(null),'
        ' askedImage({imageId: "i2", index: 6}),'
        ' askedFilter({classIds: ["c2"]}, {segment: null, level: null, check: "classes"}).classIds,'
        " [true, false].map((geometry) =>"
        "   askedFilter({classIds: []}, {segment: null, issues: true}, geometry).kind)]",
    )
    assert first == "all"
    assert review == ["labeled", None, None, None, "review", "to_label"]  # in progress: to label
    assert image == {"id": "i1", "index": 0} and none is None
    # the place kept in the address: the image at its position, the walk of the classes of the address
    assert kept == {"id": "i2", "index": 6} and walk == ["c2"]
    assert issues == ["issues", "all"]  # the geometry filter, on a screen of boxes or shapes only
    lightbox = read_static("js", "components", "lightbox.js")
    assert 'hidden: !openInLabel, text: t("ui.data.lightbox.open_in_label")' in lightbox
    assert "close();\n    openInLabel(image);" in lightbox
    shell = read_static("js", "shell", "image-filter.js")
    assert (
        "requestReview(projectId, { segment: null, level: null, includeReference: false, imageId: image.id"
        in shell
    )
    assert 'window.location.hash = sectionHref("label");' in shell
    viewers = (("components", "data", "data-selection.js"), ("components", "curation", "curation-viewer.js"))
    for path in viewers:
        assert "openImageInLabel(s.project.id, image)" in read_static("js", *path)
    for path in (("components", "label", "label-screen.js"), ("components", "boxes", "box-build.js")):
        assert "s.queue.reload(s.filter, askedImage(s.asked));" in read_static("js", *path)


@needs_node
def test_show_everything_resets_the_review_filter_and_keeps_the_chosen_classes():
    shown = dom_run(
        ("components", "review", "review-scope.js"),
        """
        const calls = [];
        const log = (name) => (...args) => { calls.push([name, ...args]); };
        const s = {
          classIds: ["b"],
          filter: { kind: "to_label", classIds: [] },
          reviewFilter: { set: log("reviewFilter.set") },
          filters: { set: log("filters.set") },
          queue: { reload: log("queue.reload") },
        };
        mod.showEverything(s);
        return { filter: s.filter, calls };
        """,
    )
    expected = {"kind": "class", "classIds": ["b"]}
    assert shown["filter"] == expected
    assert shown["calls"] == [
        ["reviewFilter.set", {"segment": None, "level": None}],
        ["filters.set", expected],
        ["queue.reload", expected],
    ]
