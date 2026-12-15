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
