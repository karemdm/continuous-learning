# ruff: noqa: E501 (lines of JavaScript)

from tests.continuous_learning.web.page_helpers import needs_node, node_json, read_static


@needs_node
def test_the_image_filter_takes_several_classes_and_composes_them_with_the_other_filters():
    names = "ALL, filterQuery"
    expression = """(() => ({
  query: [
    filterQuery(ALL),
    filterQuery({ kind: "class", classIds: ["c003"] }),
    filterQuery({ kind: "class", classIds: ["c003", "c004"] }),
    filterQuery({ kind: "labeled", classIds: ["c001"] }),
    filterQuery({ kind: "review", classIds: ["c001", "c002"], level: "uncertain", includeReference: true }),
    filterQuery({ kind: "to_label", classIds: [] }),
    filterQuery({ kind: "level", classIds: ["c002"], level: "likely" }),
    filterQuery({ kind: "reference", classIds: ["c001"] }),
    filterQuery({ kind: "unlabeled" }),
    filterQuery({ kind: "issues", classIds: ["c001"] }),
    filterQuery({ kind: "to_label", classIds: [], order: "useful" }),
    filterQuery({ kind: "review", classIds: [], level: "likely", order: "useful" }),
    filterQuery({ kind: "review", classIds: [], order: "different" }),
    filterQuery({ kind: "to_label", classIds: [], order: "different" }),
  ],
}))()"""
    result = node_json(("shell", "image-filter.js"), names, expression)
    assert result["query"] == [
        "state=all",
        "state=all&class_id=c003",
        "state=all&class_id=c003&class_id=c004",
        "state=labeled&class_id=c001",
        "suggested=true&sort=review&level=uncertain&include_reference=true&class_id=c001&class_id=c002",
        "suggested=false",
        "state=all&level=likely&class_id=c002",
        "role=reference",
        "state=unlabeled",
        "state=all&geometry_issues=true&class_id=c001",  # the images whose objects the geometry checks flag
        "suggested=false&sort=useful",
        "suggested=true&sort=useful&level=likely",
        "suggested=true&sort=different",
        "suggested=false",  # To label has no score to order by
    ]


@needs_node
def test_the_chip_check_lists_the_images_marked_as_having_no_object_where_a_version_found_a_box():
    expression = """[
  filterQuery({ kind: "review", classIds: ["c001"], level: CHECK }),
  filterQuery({ kind: "review", classIds: [], level: CHECK, order: "useful", includeReference: true }),
]"""
    result = node_json(("shell", "image-filter.js"), "CHECK, filterQuery", expression)
    assert result == [
        "suggested=true&check=true&sort=review&class_id=c001",
        "suggested=true&check=true&sort=useful&include_reference=true",
    ]


@needs_node
def test_choosing_classes_alone_shows_the_labelled_images_and_inside_a_segment_keeps_the_segment():
    expression = """(() => ({
  alone: [withClassIds(ALL, ["c001"]), withClassIds({ kind: "class", classIds: ["c001"] }, []), withClassIds({ kind: "reference", classIds: [] }, ["c002"])],
  segment: [withClassIds({ kind: "review", classIds: [], level: "uncertain", includeReference: true }, ["c001", "c002"]), withClassIds({ kind: "to_label", classIds: ["c001"] }, [])],
}))()"""  # noqa: E501 (JavaScript lines)
    result = node_json(("shell", "image-filter.js"), "ALL, withClassIds", expression)
    assert result["alone"] == [
        {"kind": "class", "classIds": ["c001"]},
        {"kind": "all", "classIds": []},
        {"kind": "class", "classIds": ["c002"]},
    ]
    assert result["segment"] == [
        {"kind": "review", "classIds": ["c001", "c002"], "level": "uncertain", "includeReference": True},
        {"kind": "to_label", "classIds": []},
    ]


@needs_node
def test_the_filter_by_states_has_a_query_and_leaves_the_list_when_the_image_changes_state():
    names = "filterQuery, matchesStatus"
    expression = """(() => ({
  query: [
    filterQuery({ kind: "status", classIds: [], status: ["complete"] }),
    filterQuery({ kind: "status", classIds: ["c001"], status: ["complete", "no_object"], includeReference: true }),
    filterQuery({ kind: "status", classIds: [] }),
  ],
  match: [
    matchesStatus({ kind: "status", status: ["in_progress"] }, "in_progress"),
    matchesStatus({ kind: "status", status: ["in_progress"] }, "complete"),
    matchesStatus({ kind: "status", status: ["complete", "no_object"] }, "no_object"),
    matchesStatus({ kind: "labeled" }, "to_label"),
  ],
}))()"""  # noqa: E501 (JavaScript lines)
    result = node_json(("shell", "image-filter.js"), names, expression)
    assert result["query"] == [
        "state=all&status=complete",
        "state=all&status=complete&status=no_object&include_reference=true&class_id=c001",
        "state=all",
    ]
    assert result["match"] == [True, False, True, True]


@needs_node
def test_the_classes_of_the_filter_live_in_the_route_and_unknown_ones_are_dropped():
    names = "classIdsFromRoute, routeWithClasses, CLASS_FILTER_MAX"
    expression = """(() => {
  const classes = ["c001", "c002", "c003", "c004"].map((id) => ({ id }));
  return {
    read: [
      classIdsFromRoute("#/p/p0001/data?class=c004,c001", classes),
      classIdsFromRoute("#/p/p0001/data?class=c009,c002,c002", classes),
      classIdsFromRoute("#/p/p0001/data?class=c009", classes),
      classIdsFromRoute("#/p/p0001/data", classes),
      classIdsFromRoute("#/p/p0001/data?class=", classes),
    ],
    write: [
      routeWithClasses("#/p/p0001/data", ["c004", "c001"], classes),
      routeWithClasses("#/p/p0001/data?class=c001&x=1", [], classes),
      routeWithClasses("#/p/p0001/data", ["c009"], classes),
    ],
    round: classIdsFromRoute(routeWithClasses("#/p/p0001/data", ["c003", "c002"], classes), classes),
    max: CLASS_FILTER_MAX,
  };
})()"""
    result = node_json(("shell", "image-filter.js"), names, expression)
    assert result["read"] == [["c001", "c004"], ["c002"], [], [], []]
    assert result["write"] == ["#/p/p0001/data?class=c001,c004", "#/p/p0001/data?x=1", "#/p/p0001/data"]
    assert result["round"] == ["c002", "c003"]
    assert result["max"] == 50


@needs_node
def test_the_segment_of_the_filter_lives_in_the_route_and_another_one_is_a_step_back_undoes():
    # the segment was not in the address, so Back did not go to the segment before
    names = "segmentFromRoute, keepSegmentInRoute"
    expression = """(() => {
  const steps = [];
  globalThis.window = { location: { hash: "#/p/p0001/data?class=c001" }, history: {
    pushState: (state, title, url) => { steps.push(["push", url]); window.location.hash = url; },
    replaceState: (state, title, url) => { steps.push(["replace", url]); window.location.hash = url; },
  } };
  keepSegmentInRoute({ kind: "review", classIds: [] });
  keepSegmentInRoute({ kind: "review", classIds: [] });
  keepSegmentInRoute({ kind: "status", status: ["complete"] });
  keepSegmentInRoute({ kind: "all", classIds: [] });
  keepSegmentInRoute({ kind: "to_label", classIds: [] }, false);
  return {
    steps,
    read: ["?segment=review", "?segment=labeled&class=c001", "?segment=other", ""].map(
      (query) => segmentFromRoute(`#/p/p0001/data${query}`),
    ),
  };
})()"""
    result = node_json(("shell", "image-filter.js"), names, expression)
    assert result["steps"] == [
        ["push", "#/p/p0001/data?class=c001&segment=review"],
        ["push", "#/p/p0001/data?class=c001&segment=labeled"],
        ["push", "#/p/p0001/data?class=c001"],
        ["replace", "#/p/p0001/data?class=c001&segment=to_label"],
    ]
    assert result["read"] == ["review", "labeled", None, None]


@needs_node
def test_check_labels_walks_the_labels_not_checked_yet_of_the_chosen_classes_and_only_the_flagged_ones_on_request():
    expression = """[
  filterQuery({ kind: CHECKING, classIds: [] }),
  filterQuery({ kind: CHECKING, classIds: ["c001", "c002"] }),
  filterQuery({ kind: CHECKING, classIds: [], flagged: true }),
  filterQuery({ kind: CHECKING, classIds: ["c001"], flagged: true }),
]"""
    result = node_json(("shell", "image-filter.js"), "CHECKING, filterQuery", expression)
    assert result == [
        "state=labeled&checked=false",
        "state=labeled&checked=false&class_id=c001&class_id=c002",
        "state=labeled&checked=false&flagged=true",
        "state=labeled&checked=false&flagged=true&class_id=c001",
    ]


def test_the_check_is_written_before_the_image_leaves_the_walk_and_confirm_comes_before_the_class_letters():
    # the next page must never bring a checked image back; Confirm (C) and Flag must win over the class letters
    check = read_static("js", "components", "label", "label-check.js")
    assert check.index("/checked/add") < check.index("s.queue.remove(image.id)")
    wire = read_static("js", "components", "label", "label-wire.js")
    key = '...keyMatch("label.confirm", () => isChecking(s))'
    assert key in wire and wire.index(key) < wire.index("flagKey(s),") < wire.index("match: isLetter")
    css = read_static("css", "flags.css")
    assert ".label-check-open, .label-check .btn, .label-check-which { min-block-size: 44px; }" in css
