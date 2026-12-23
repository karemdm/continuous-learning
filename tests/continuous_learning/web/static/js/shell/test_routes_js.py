from tests.continuous_learning.web.page_helpers import needs_node, node_json


@needs_node
def test_the_query_of_an_address_is_read_written_and_kept_by_the_redirect():
    names = "parseHash, legacyRedirect, projectHref, readQuery, withQueryKey"
    expression = """(() => ({
  read: [readQuery("#/p/p0001/data?class=c001,c004"), readQuery("#/p/p0001/data"), readQuery("#/x?a=1&b=%20&a=2&=z&c")],
  parsed: parseHash("#/p/p0001/data?class=c001").query,
  href: [projectHref("p0001", "data", null, null, { class: "c001,c004" }), projectHref("p0001", "label", 3, 2, { class: "c002" }), projectHref("p0001", "data", null, null, { class: "" })],
  set: [withQueryKey("#/p/p0001/data", "class", "c001"), withQueryKey("#/p/p0001/data?class=c001&x=1", "class", ""), withQueryKey("#/p/p0001/data?x=1", "class", "c002,c003")],
  keep: [legacyRedirect("#/p/p0001/data?class=c001,c004", null), legacyRedirect("#/p/p0001/data/?class=c001", null)],
  broken: readQuery("#/p/p0001/data?class=%E0%A4%A"),
}))()"""  # noqa: E501 (JavaScript lines)
    result = node_json(("shell", "routes.js"), names, expression)
    assert result["read"] == [{"class": "c001,c004"}, {}, {"a": "2", "b": " ", "c": ""}]
    assert result["parsed"] == {"class": "c001"}
    assert result["href"] == [
        "#/p/p0001/data?class=c001,c004",
        "#/p/p0001/label/3/2?class=c002",
        "#/p/p0001/data",
    ]
    assert result["set"] == [
        "#/p/p0001/data?class=c001",
        "#/p/p0001/data?x=1",
        "#/p/p0001/data?x=1&class=c002,c003",
    ]
    assert result["keep"] == [
        None,
        "#/p/p0001/data?class=c001",
    ]  # a good address stays; a short one keeps its query
    assert result["broken"] == {}


@needs_node
def test_addresses_are_read_and_old_ones_are_rewritten_to_the_project_routes():
    names = "parseHash, legacyRedirect, projectHref"
    expression = """(() => {
  const read = (hash) => { const { kind, projectId, section, scope } = parseHash(hash); return [kind, projectId, section, scope]; };
  return {
    app: [read(""), read("#/projects"), read("#/settings"), read("#/whatever"), read("#/activity?show=done")],
    project: [read("#/p/p0001/overview"), read("#/p/p0001/data"), read("#/p/p0002/models"), read("#/p/p0001/settings")],
    label: [read("#/p/p0001/label"), read("#/p/p0001/label/3"), read("#/p/p0001/label/3/2"), read("#/p/p0001/label/x/2")],
    unknown_section: read("#/p/p0001/nope"),
    bad_id: [read("#/p/xyz/data"), read("#/p/")],
    href: [projectHref("p0001"), projectHref("p0001", "data"), projectHref("p0001", "label", 3), projectHref("p0001", "label", 3, 2), projectHref("p0001", "data", 3, 2)],
    old: ["#/data", "#/label", "#/label/3", "#/label/3/2", "#/models", "#/evaluate", "#/overview", "#/projects/p0007"].map((hash) => legacyRedirect(hash, "p0001")),
    no_project: ["#/data", "#/label/3/2"].map((hash) => legacyRedirect(hash, null)),
    keep: ["", "#/projects", "#/settings", "#/activity", "#/p/p0001/data", "#/p/p0001/label/3/2"].map((hash) => legacyRedirect(hash, "p0001")),
    complete: ["#/p/p0001", "#/p/p0001/", "#/p/p0001/nope", "#/p/p0001/data/"].map((hash) => legacyRedirect(hash, null)),
    unknown: ["#/foo", "#/foo/bar", "#/projects/", "#/settings/x", "#/nada?x=1"].map((hash) => legacyRedirect(hash, "p0001")),
  };
})()"""  # noqa: E501 (JavaScript lines)
    result = node_json(("shell", "routes.js"), names, expression)
    assert result["app"] == [
        ["projects", None, None, None],
        ["projects", None, None, None],
        ["settings", None, None, None],
        ["projects", None, None, None],
        ["activity", None, None, None],
    ]
    assert [item[:3] for item in result["project"]] == [
        ["project", "p0001", "overview"],
        ["project", "p0001", "data"],
        ["project", "p0002", "models"],
        ["project", "p0001", "settings"],
    ]
    assert [item[3] for item in result["label"]] == [
        None,
        {"task": 3, "job": None},
        {"task": 3, "job": 2},
        None,
    ]
    assert result["unknown_section"][:3] == ["project", "p0001", "overview"]
    assert [item[0] for item in result["bad_id"]] == ["not-found", "not-found"]
    assert result["href"] == [
        "#/p/p0001/overview",
        "#/p/p0001/data",
        "#/p/p0001/label/3",
        "#/p/p0001/label/3/2",
        "#/p/p0001/data",  # only Label takes a task and a job
    ]
    assert result["old"] == [
        "#/p/p0001/data",
        "#/p/p0001/label",
        "#/p/p0001/label/3",
        "#/p/p0001/label/3/2",
        "#/p/p0001/models",
        "#/p/p0001/evaluate",
        "#/p/p0001/overview",
        "#/p/p0007/overview",
    ]
    assert result["no_project"] == ["#/projects", "#/projects"]  # nothing to open: the list of projects
    assert result["keep"] == [None] * 6
    assert result["complete"] == [
        "#/p/p0001/overview",
        "#/p/p0001/overview",
        "#/p/p0001/overview",
        "#/p/p0001/data",
    ]
    assert result["unknown"] == ["#/projects", "#/projects", "#/projects", "#/settings", "#/projects"]


@needs_node
def test_the_tab_of_models_is_part_of_its_address():
    names = "parseHash, legacyRedirect, modelsHref"
    expression = """(() => {
  const tab = (hash) => parseHash(hash).tab;
  return {
    tabs: ["#/p/p0001/models", "#/p/p0001/models/train", "#/p/p0001/models/runs", "#/p/p0001/models/versions", "#/p/p0001/models/nope", "#/p/p0001/data/runs"].map(tab),
    old_query: [tab("#/p/p0001/models?tab=versions"), tab("#/p/p0001/models?tab=nope"), tab("#/p/p0001/models/runs?tab=versions")],
    href: [modelsHref("p0001"), modelsHref("p0001", "versions"), modelsHref("p0001", "nope"), modelsHref("p0001", "train", { family: "cls-memory-dinov2" })],
    keep: ["#/p/p0001/models", "#/p/p0001/models/versions", "#/p/p0001/models/runs?run=j1"].map((hash) => legacyRedirect(hash, null)),
    rewrite: ["#/p/p0001/models?tab=runs", "#/p/p0001/models/nope", "#/p/p0001/models/versions/x", "#/models"].map((hash) => legacyRedirect(hash, "p0001")),
  };
})()"""  # noqa: E501 (JavaScript lines)
    result = node_json(("shell", "routes.js"), names, expression)
    assert result["tabs"] == [None, "train", "runs", "versions", None, None]  # only Models has tabs
    assert result["old_query"] == ["versions", None, "runs"]  # the path wins over an old `?tab=`
    assert result["href"] == [
        "#/p/p0001/models",
        "#/p/p0001/models/versions",
        "#/p/p0001/models",
        "#/p/p0001/models/train?family=cls-memory-dinov2",
    ]
    assert result["keep"] == [None, None, None]
    assert result["rewrite"] == [
        "#/p/p0001/models/runs",  # an old link with the tab in the query
        "#/p/p0001/models",
        "#/p/p0001/models/versions",
        "#/p/p0001/models",
    ]


@needs_node
def test_the_trash_page_lives_under_the_settings():
    names = "parseHash, legacyRedirect"
    expression = """(() => ({
  tabs: ["#/settings", "#/settings/trash", "#/settings/trash/x", "#/settings/nope", "#/settings/storage"].map((hash) => [parseHash(hash).kind, parseHash(hash).tab]),
  redirect: ["#/settings/trash", "#/settings/trash/x", "#/settings/nope", "#/settings/storage"].map((hash) => legacyRedirect(hash, null)),
}))()"""  # noqa: E501 (JavaScript lines)
    result = node_json(("shell", "routes.js"), names, expression)
    assert result["tabs"] == [
        ["settings", None],
        ["settings", "trash"],
        ["settings", None],
        ["settings", None],
        ["settings", "storage"],
    ]
    assert result["redirect"] == [None, "#/settings", "#/settings", None]


@needs_node
def test_a_settings_tab_asked_with_a_query_opens_that_tab():
    hashes = '["#/settings?tab=components", "#/settings?tab=general", "#/settings?tab=nope"]'
    result = node_json(
        ("shell", "routes.js"), "legacyRedirect", f"{hashes}.map((hash) => legacyRedirect(hash, null))"
    )
    assert result == ["#/settings/components", "#/settings", None]


@needs_node
def test_the_label_address_of_a_project_is_the_one_remembered_last_else_the_start():
    names = "labelAddress, rememberLabelAddress"
    expression = """(() => {
  const before = labelAddress("p0001");
  rememberLabelAddress("p0001", "#/p/p0001/label/1?image=a&at=4");
  rememberLabelAddress("p0001", "#/p/p0001/label/1?image=b&at=5");
  return [before, labelAddress("p0001"), labelAddress("p0002")];
})()"""
    result = node_json(("shell", "routes.js"), names, expression)
    assert result == ["#/p/p0001/label", "#/p/p0001/label/1?image=b&at=5", "#/p/p0002/label"]
