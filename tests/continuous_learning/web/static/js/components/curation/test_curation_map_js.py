from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node, node_json

MODULE = ("components", "curation", "curation-map.js")

SETUP = """
window.addEventListener = () => {};
globalThis.fetch = async () => ({
  status: 200,
  ok: true,
  headers: { get: () => null },
  json: async () => ({ ready: false, reason: "not_embedded" }),
});
const events = [];
const section = (data = null) => {
  const controller = new AbortController();
  const made = mod.createMapSection({
    project: { id: "p", type: "detection" },
    classes: [],
    signal: controller.signal,
    getTask: () => null,
    getRegions: () => [],
    onEmbed: async () => events.push("embed"),
    onOpenGroup: (group) => events.push(group),
    onDraft: () => {},
    onEdit: () => {},
  });
  made.m.data = data;
  return made;
};
"""


@needs_node
def test_the_curation_map_fills_the_window_height_side_by_side_and_stays_square_when_stacked():
    # from 1100 px the map is the window less its head;
    # the room above and under is measured (a fixed 200 px left it 144 px below the fold), at least 360 px
    code = "[mapHeight(1200, {width: 1920, height: 1000}, 402), "
    code += (
        "mapHeight(700, {width: 1440, height: 900}, 442), mapHeight(500, {width: 900, height: 900}, 300), "
    )
    code += "mapHeight(900, {width: 1000, height: 1200}), "
    code += "mapHeight(1200, {width: 1920, height: 1080}, 300.6)]"
    module = ("components", "curation", "curation-map.js")
    assert node_json(module, "mapHeight", code) == [598, 458, 500, 640, 779]


@needs_node
def test_the_map_canvas_takes_keys_as_an_application_and_points_to_their_list():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const { element } = section();
        const canvas = element.querySelector("canvas");
        const keys = element.querySelector("#cur-map-keys");
        return {
          role: canvas.getAttribute("role"),
          describedBy: canvas.getAttribute("aria-describedby"),
          keys: keys.textContent,
          hiddenFromSight: keys.classList.contains("sr-only"),
          tabindex: canvas.getAttribute("tabindex"),
        };
        """,
    )
    assert shown == {
        "role": "application",
        "describedBy": "cur-map-keys",
        "keys": "ui.curation.map.keys",
        "hiddenFromSight": True,
        "tabindex": "0",
    }


@needs_node
def test_before_the_images_are_embedded_the_map_shows_one_empty_state_and_hides_its_tools():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const made = section();
        const before = {
          card: made.element.hidden,
          shape: made.element.querySelector(".cur-map-skeleton").hidden,
          message: made.element.querySelector(".cur-map-message").textContent,
          frame: made.element.querySelector(".cur-map-frame").hidden,
        };
        await made.load();
        const { element } = made;
        const block = element.querySelector(".cur-embed-block");
        block.querySelector("button").click();
        await tick();
        return {
          before,
          after: element.hidden,
          shapeAfter: element.querySelector(".cur-map-skeleton").hidden,
          lead: block.querySelector("p").textContent,
          toolbarHidden: element.querySelector(".cur-map-tools").hidden,
          frameHidden: element.querySelector(".cur-map-frame").hidden,
          messageHidden: element.querySelector(".cur-map-message").hidden,
          events,
        };
        """,
    )
    # before the map is read: the grey shape of the map and one line, no empty frame and no tools
    loading = {"card": False, "shape": False, "message": "ui.curation.map.loading", "frame": True}
    assert shown["before"] == loading
    assert shown["after"] is False and shown["shapeAfter"] is True
    assert shown["lead"] == "ui.curation.map.empty_lead"
    assert shown["toolbarHidden"] is True and shown["frameHidden"] is True
    assert shown["messageHidden"] is False and shown["events"] == ["embed"]


@needs_node
def test_the_hover_tip_asks_for_a_thumbnail_only_where_the_pointer_rests():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const made = section({ ids: ["a.jpg", "b.jpg"] });
        const { m } = made;
        const wait = (ms) => new Promise((done) => setTimeout(done, ms));
        m.hooks.onHover(0, 10, 10);
        const atOnce = {
          name: m.tipName.textContent,
          src: m.tipImage.getAttribute("src"),
          hidden: m.tip.hidden,
        };
        m.hooks.onHover(1, 20, 20);
        await wait(20);
        const moved = m.tipImage.getAttribute("src");
        await wait(200);
        const rested = m.tipImage.getAttribute("src");
        m.hooks.onHover(-1, 0, 0);
        return { atOnce, moved, rested, after: m.tip.hidden };
        """,
    )
    assert shown["atOnce"] == {"name": "a.jpg", "src": None, "hidden": False}
    assert shown["moved"] is None
    assert shown["rested"] == "/api/images/b.jpg/thumb" and shown["after"] is True


@needs_node
def test_enter_on_a_cluster_chip_opens_the_group_and_the_arrows_move_between_chips():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const { m, clusters } = section();
        const chips = [4, 7].map((id) => {
          const chip = document.createElement("button");
          chip.setAttribute("data-cluster", String(id));
          clusters.append(chip);
          return chip;
        });
        const press = (target, key) => {
          const event = new Event("keydown", { bubbles: true, cancelable: true });
          event.key = key;
          target.dispatchEvent(event);
          return event.defaultPrevented;
        };
        const prevented = press(chips[1], "Enter");
        chips[0].focus();
        press(chips[0], "ArrowRight");
        const moved = document.activeElement === chips[1];
        return { prevented, events, moved };
        """,
    )
    assert shown == {"prevented": True, "events": [{"kind": "cluster", "id": 7}], "moved": True}


@needs_node
def test_the_toolbar_is_written_again_only_when_the_language_changes():
    shown = dom_run(
        MODULE,
        SETUP
        + """
        const made = section();
        const { m } = made;
        const tools = () => m.toolbar.children.slice();
        const before = tools();
        made.repaint();
        const same = tools().every((node, at) => node === before[at]) && before.length > 0;
        m.language = "other";
        made.repaint();
        const after = tools();
        const fresh = after.every((node, at) => node !== before[at]);
        return { same, rebuilt: after.length === before.length && fresh };
        """,
    )
    assert shown == {"same": True, "rebuilt": True}


@needs_node
def test_a_cluster_of_one_class_says_all_and_a_mixed_one_says_mostly_with_its_share():
    shown = dom_run(
        MODULE,
        """
        const one = { id: 0, size: 4, class: "rose", share: 1 };
        const mixed = { id: 1, size: 5, class: "rose", share: 0.996 };
        const plain = { id: 2, size: 3, class: null, share: null };
        const half = { id: 3, size: 6, class: "rose", share: 0.5 };
        const small = { id: 4, size: 7, class: "rose", share: 0.1 };
        return [one, mixed, plain, half, small].map((cluster) => mod.clusterText(cluster));
        """,
    )
    # "mostly" only above half the taught images; a smaller share names the largest class
    names = ("all", "mostly", "plain", "largest", "largest")
    assert shown == [f"ui.curation.map.cluster_{name}" for name in names]
