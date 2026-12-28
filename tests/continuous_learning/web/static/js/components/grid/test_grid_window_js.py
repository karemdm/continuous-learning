# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json

MODULE = ("components", "grid", "grid-window.js")

SETUP = """
globalThis.getComputedStyle = () => ({ gridTemplateColumns: "100px 100px 100px 100px", rowGap: "0", overflowY: "auto" });
const asked = [];
globalThis.fetch = async (url) => {
  asked.push(decodeURIComponent(url));
  const items = Array.from({ length: 120 }, (_, at) => ({ id: `i${at}`, name: `n${at}`, width: 10, height: 10 }));
  return { ok: true, status: 200, json: async () => ({ items, total: 1000 }), headers: new Headers() };
};
const scroller = document.createElement("div");
scroller.scrollBy = () => {};
const list = document.createElement("ul");
scroller.append(list);
document.body.append(scroller);
const decorated = [];
const s = {
  list, scroller, images: [], total: 0, drawn: { from: 0, to: 0 }, pages: new Map(), selected: new Set(),
  changed: () => {}, signal: liveSignal(), generation: 0, classes: new Map(), newSince: null,
  filter: {}, projectId: "p1", scope: { type: "detection", tag: ["a", "b"], reference: "only" },
  decorate: (cell, image) => decorated.push(image.id), activeIndex: 0,
};
"""


@needs_node
def test_only_the_rows_on_screen_and_a_few_around_them_are_drawn():
    ranges = node_json(
        MODULE,
        "visibleRange",
        "[-10000, 300, -1000000].map((top) => visibleRange({ top, viewTop: 0, viewBottom: 800,"
        " rowHeight: 100, columns: 8, total: 20000 }))",
    )
    middle, top, end = ranges
    assert middle == {"firstRow": 97, "lastRow": 111, "rows": 2500, "from": 776, "to": 888}
    assert top["firstRow"] == 0 and top["to"] == 8 * 8  # five rows on screen and three spare below
    assert end["lastRow"] == end["rows"] == 2500 and end["to"] == 20000
    assert all(item["to"] - item["from"] <= 14 * 8 for item in ranges)


@needs_node
def test_the_grid_asks_for_pages_with_the_scope_as_repeated_keys_and_decorates_its_tiles():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        await mod.loadPage(s, 0);
        const query = new URLSearchParams(asked[0].split("?")[1]);
        return { asked: asked.length, tags: query.getAll("tag"), reference: query.get("reference"),
          window: [query.get("offset"), query.get("limit")], total: s.total, decorated: decorated.length };
        """,
    )
    assert shown["asked"] == 1 and shown["total"] == 1000
    assert shown["tags"] == ["a", "b"] and shown["reference"] == "only"
    assert shown["window"] == ["0", "120"]
    assert shown["decorated"] > 0


@needs_node
def test_the_empty_rows_above_and_below_are_padding_so_the_scroll_bar_is_the_one_of_the_whole_list():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        await mod.loadPage(s, 0);
        const one = s.list.style.paddingBlock;
        s.drawn = { from: 0, to: 0 };
        mod.draw(s);
        return [one, s.list.style.paddingBlock, s.list.children.length < s.total];
        """,
    )
    assert shown[2] is True
    # the rows not drawn below (250 rows of 100 px) are padding, so the bar spans the whole list
    assert shown[0].split(" ")[1] != "0px"


@needs_node
def test_the_ids_of_every_match_are_read_in_pages_of_five_hundred_with_the_filter_and_scope():
    shown = dom_run(
        MODULE,
        """
        const asked = [];
        globalThis.fetch = async (url) => {
          const offset = Number(/offset=(\\d+)/.exec(url)[1]);
          asked.push(decodeURIComponent(url));
          const items = Array.from({ length: Math.min(500, 1344 - offset) }, (_, at) => ({ id: `i${offset + at}` }));
          return { ok: true, status: 200, json: async () => ({ items, total: 1344 }), headers: new Headers() };
        };
        const s = { signal: liveSignal(), generation: 0, filter: {}, projectId: "p1", total: 1344,
          scope: { type: "classification", tag: ["a", "b"] } };
        const ids = await mod.readMatchingIds(s);
        const stale = { ...s, generation: 0 };
        const pending = mod.readMatchingIds(stale);
        stale.generation = 1;  // the list changed while the pages were coming
        return { count: ids.length, first: ids[0], last: ids.at(-1), unique: new Set(ids).size, asked, stale: await pending };
        """,
    )
    assert (shown["count"], shown["first"], shown["last"], shown["unique"]) == (1344, "i0", "i1343", 1344)
    assert [url.split("&")[0].split("?")[1] for url in shown["asked"][:3]] == [
        "offset=0",
        "offset=500",
        "offset=1000",
    ]
    assert "limit=500" in shown["asked"][0] and "tag=a&tag=b" in shown["asked"][0]
    assert shown["stale"] is None


@needs_node
def test_the_selected_images_are_given_in_full_also_the_pages_not_read_yet():
    shown = dom_run(
        MODULE,
        """
        const asked = [];
        globalThis.fetch = async (url) => {
          const offset = Number(new URL(url, "http://x").searchParams.get("offset"));
          asked.push(offset);
          const items = Array.from({ length: Math.min(500, 1200 - offset) }, (_, at) => ({ id: `i${offset + at}`, tags: ["t"] }));
          return { ok: true, status: 200, json: async () => ({ items, total: 1200 }), headers: new Headers() };
        };
        const onScreen = { id: "i3", tags: ["on screen"] };
        const s = { signal: liveSignal(), generation: 0, filter: {}, projectId: "p1", total: 1200, scope: {},
          images: [onScreen], selected: new Set(["i3", "i700"]) };
        const images = await mod.readSelectedImages(s);
        const first = { ...s, selected: new Set(["i3"]) };
        const read = await mod.readSelectedImages(first);
        return { ids: images.map((image) => image.id), tags: images.map((image) => image.tags[0]), asked, same: read[0] === onScreen };
        """,
    )
    assert shown["ids"] == ["i3", "i700"]
    assert shown["tags"] == ["on screen", "t"]  # the image on screen is used as it is
    assert shown["asked"] == [0, 500]  # it stops when every selected image is found
    assert shown["same"] is True


@needs_node
def test_a_page_that_failed_waits_for_try_again_instead_of_being_asked_at_every_scroll():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const answer = globalThis.fetch;
        globalThis.fetch = async (url) => { asked.push(url); throw new TypeError("Failed to fetch"); };
        await mod.loadPage(s, 0);
        const failed = [s.pages.get(0), s.unreachable];
        s.total = 1000;
        for (let at = 0; at < 3; at += 1) {
          mod.draw(s);
        }
        const afterScroll = asked.length;
        globalThis.fetch = answer;
        await mod.loadPage(s, 0);
        return { failed, afterScroll, again: s.pages.get(0), images: s.images.length };
        """,
    )
    assert shown["failed"] == ["failed", True]  # the server could not be reached
    assert shown["afterScroll"] == 1  # drawing again (a scroll, a resize) does not ask the failed page again
    assert shown["again"] == "done" and shown["images"] == 120  # Try again asks it


@needs_node
def test_the_pictures_are_asked_once_the_boxes_stay_and_those_that_leave_stop_reading():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const clock = fakeClock();
        await mod.loadPage(s, 0);
        const pictures = () => [...s.list.querySelectorAll(".thumb-img")];
        await clock.advance(99);
        const waiting = pictures().filter((p) => !p.hasAttribute("src") && p.dataset.src).length;
        await clock.advance(1);
        const first = pictures();
        const rect = (top) => ({ left: 0, top, right: 400, bottom: top + 25000, width: 400, height: 25000, x: 0, y: 0 });
        list.rect = rect(-500);  // five rows up: the first rows leave, the others stay
        mod.draw(s);
        const kept = first.filter((picture) => picture.isConnected);
        const gone = first.filter((picture) => !picture.isConnected);
        const counts = {
          first: first.length, gone: gone.length, goneWithSource: gone.filter((p) => p.hasAttribute("src")).length,
          kept: kept.length, keptWithSource: kept.filter((p) => p.hasAttribute("src")).length,
        };
        const second = pictures();
        const fresh = second.filter((p) => !first.includes(p));
        const freshWaiting = fresh.filter((p) => !p.hasAttribute("src")).length;
        mod.showPictures(s);
        const freshShown = fresh.filter((p) => p.getAttribute("src") === `/api/images/${p.closest(".thumb").dataset.id}/thumb`).length;
        list.rect = rect(-20000);  // far down: no box drawn before stays
        mod.draw(s);
        const drawnFrom = s.drawn.from;
        return {
          ...counts, waiting, fresh: fresh.length, freshWaiting, freshShown, drawnFrom,
          farWithSource: second.filter((p) => p.hasAttribute("src")).length,
        };
        """,
    )
    assert shown["waiting"] > 0  # no picture is asked while the boxes drawn may still change
    assert shown["fresh"] > 0 and shown["freshWaiting"] == shown["fresh"] == shown["freshShown"]
    assert shown["first"] > shown["gone"] > 0 and shown["goneWithSource"] == 0
    assert shown["kept"] > 0 and shown["keptWithSource"] == shown["kept"]
    assert shown["farWithSource"] == 0
    assert shown["drawnFrom"] > shown["first"]  # the boxes of the new place are drawn instead


@needs_node
def test_an_image_read_again_takes_a_label_saved_elsewhere_whatever_the_filter():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        s.filter = { kind: "review" };
        await mod.loadPage(s, 0);
        const other = await mod.readAgain(s, 3);  // the answer is about another image
        globalThis.fetch = async (url) => {
          asked.push(decodeURIComponent(url));
          const items = [{ id: "i3", name: "n3", width: 10, height: 10, label: { class_id: "c1", source: "human" } }];
          return { ok: true, status: 200, json: async () => ({ items, total: 1 }), headers: new Headers() };
        };
        const fresh = await mod.readAgain(s, 3);
        const same = await mod.readAgain(s, 3);
        const query = new URLSearchParams(asked.at(-1).split("?")[1]);
        return { other, same, label: fresh.label.class_id, kept: s.images[3].label.class_id,
          query: [...query.keys()].sort(), ids: query.get("ids") };
        """,
    )
    assert shown["other"] is None and shown["same"] is None  # nothing changed: nothing to tell
    assert shown["label"] == shown["kept"] == "c1"
    assert shown["query"] == ["ids", "image_state", "limit", "type"] and shown["ids"] == "i3"


@needs_node
def test_the_images_shown_are_read_again_in_one_request_and_only_those_that_changed_are_painted():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        await mod.loadPage(s, 0);
        mod.draw(s);
        globalThis.fetch = async (url) => {
          asked.push(decodeURIComponent(url));
          const items = [{ id: "i1", name: "n1", width: 10, height: 10, label: { class_id: "c1", source: "human" } }];
          return { ok: true, status: 200, json: async () => ({ items, total: 1 }), headers: new Headers() };
        };
        const before = asked.length;
        await mod.readShownAgain(s);
        const query = new URLSearchParams(asked.at(-1).split("?")[1]);
        return { requests: asked.length - before, ids: query.get("ids").split(",").length,
          drawn: s.drawn.to - s.drawn.from, label: s.images[1].label.class_id };
        """,
    )
    assert shown["requests"] == 1 and shown["ids"] == shown["drawn"] > 1
    assert shown["label"] == "c1"
