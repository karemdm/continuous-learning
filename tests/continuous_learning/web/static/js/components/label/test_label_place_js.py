# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "label", "label-place.js")

# the address of the page and a queue on its third image
PAGE = """
const replaced = [];
globalThis.location = { hash: "#/p/p0001/label/1?class=c002" };
globalThis.history = { state: null, replaceState(state, title, hash) { replaced.push(hash); location.hash = hash; } };
const queue = { current: () => ({ id: "img7" }), index: () => 2 };
const keep = (filter, includeHeld = false) => { mod.keepPlace({ project: { id: "p0001" }, filter, includeHeld, queue }); return location.hash; };
"""


@needs_node
def test_the_place_of_label_goes_into_the_address_in_place_with_the_classes_it_had():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const walk = keep({ kind: "checking", classIds: ["c002"], flagged: false });
        const flagged = keep({ kind: "checking", classIds: [], flagged: true });
        const everything = keep({ kind: "class", classIds: ["c002"] }, true);
        const review = keep({ kind: "review", classIds: [], level: "likely" });
        const geometry = keep({ kind: "issues", classIds: [] });
        keep({ kind: "review", classIds: [], level: "likely" });
        const count = replaced.length;
        keep({ kind: "review", classIds: [], level: "likely" });
        return { walk, flagged, everything, review, geometry, same: replaced.length === count };
        """,
    )
    base = "#/p/p0001/label/1?class=c002"
    assert shown["walk"] == f"{base}&check=all&image=img7&at=2"
    assert shown["flagged"] == f"{base}&check=flagged&image=img7&at=2"
    assert shown["everything"] == f"{base}&image=img7&at=2&segment=all&held=1"
    assert shown["review"] == f"{base}&image=img7&at=2&segment=review&level=likely"
    assert shown["geometry"] == f"{base}&image=img7&at=2&check=geometry"
    assert shown["same"] is True  # the same place writes nothing


@needs_node
def test_an_address_gives_back_the_place_and_one_without_segment_walk_or_image_gives_none():
    shown = dom_run(
        MODULE,
        """
        const read = (query) => mod.placeFromRoute(`#/p/p0001/label/1?${query}`);
        return [read("segment=labeled&image=a&at=4"), read("check=flagged"), read("check=all&segment=review&level=x"),
          read("segment=all&held=1&image=b&at=-3"), read("image=a&at=4"), read("check=geometry&image=c&at=1"), read("segment=other")];
        """,
    )
    assert shown == [
        {"segment": "labeled", "level": None, "includeReference": False, "imageId": "a", "index": 4},
        {"segment": None, "level": None, "includeReference": False, "check": "flagged"},
        {"segment": "review", "level": None, "includeReference": False, "check": "classes"},
        {"segment": None, "level": None, "includeReference": True, "imageId": "b", "index": 0},
        {"segment": None, "level": None, "includeReference": False, "imageId": "a", "index": 4},
        {
            "segment": None,
            "level": None,
            "includeReference": False,
            "issues": True,
            "imageId": "c",
            "index": 1,
        },
        None,
    ]
