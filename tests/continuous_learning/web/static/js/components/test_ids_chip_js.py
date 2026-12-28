from tests.continuous_learning.web.page_helpers import needs_node, node_json


@needs_node
def test_the_ids_filter_reads_the_address_and_asks_for_the_ids_and_nothing_when_there_are_none():
    expression = (
        "[idsFromRoute('#/p/p0001/data?ids=a1,%20b2,,a1,c3'), idsFromRoute('#/p/p0001/data'),"
        " idsFromRoute('#/p/p0001/data?ids=' + Array.from({length: 600}, (_, n) => 'i' + n).join(',')"
        ").length,"
        " idsQuery(['a1', 'b2']), idsQuery([]), routeWithIds('#/p/p0001/data?class=c001', ['a1', 'b2']),"
        " routeWithIds('#/p/p0001/data?ids=a1&class=c001', []), IDS_MAX,"
        " routeWithIds('#/p/p0001/data', ['a1'], 'red rose'),"
        " routeWithIds('#/p/p0001/data?ids=a1&text=x', []),"
        " textFromRoute('#/p/p0001/data?ids=a1&text=red%20rose'), textFromRoute('#/p/p0001/data?ids=a1')]"
    )
    names = "idsFromRoute, idsQuery, routeWithIds, textFromRoute, IDS_MAX"
    result = node_json(("components", "ids-chip.js"), names, expression)
    assert result == [
        ["a1", "b2", "c3"],
        [],
        500,
        {"ids": "a1,b2"},
        {},
        "#/p/p0001/data?class=c001&ids=a1,b2",
        "#/p/p0001/data?class=c001",
        500,
        "#/p/p0001/data?ids=a1&text=red%20rose",
        "#/p/p0001/data",
        "red rose",
        "",
    ]


@needs_node
def test_a_region_of_a_link_goes_to_the_list_instead_of_the_ids_and_leaves_with_any_change_of_them():
    expression = (
        "[regionFromRoute('#/p/p0001/data?region=r3'), regionFromRoute('#/p/p0001/data'),"
        " idsQuery(['a1'], 'r3'), idsQuery([], ''), routeWithIds('#/p/p0001/data?region=r3&class=c001', [])]"
    )
    result = node_json(("components", "ids-chip.js"), "idsQuery, regionFromRoute, routeWithIds", expression)
    assert result == ["r3", "", {"region": "r3"}, {}, "#/p/p0001/data?class=c001"]


@needs_node
def test_the_ids_curation_sent_are_marked_so_until_the_ids_change():
    expression = (
        "[curationFromRoute('#/p/p0001/data?ids=a1&from=curation'),"
        " curationFromRoute('#/p/p0001/data?ids=a1'),"
        " routeWithIds('#/p/p0001/data?ids=a1&from=curation', ['b2'])]"
    )
    result = node_json(("components", "ids-chip.js"), "curationFromRoute, routeWithIds", expression)
    assert result == [True, False, "#/p/p0001/data?ids=b2"]
