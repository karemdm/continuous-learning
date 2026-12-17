from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "class-multi-dialog.js")

SETUP = """
const setAttribute = Element.prototype.setAttribute;
Element.prototype.setAttribute = function (name, value) {
  setAttribute.call(this, name, value);
  if (name === "checked") this.checked = true;
};
const click = Element.prototype.click;
Element.prototype.click = function () {
  if (this.getAttribute("type") === "checkbox") {
    this.checked = !this.checked;
    this.dispatchEvent(new Event("change", { bubbles: true }));
  }
  click.call(this);
};
const classes = [
  { id: "c1", name: "Cat", color: "#ff0000" },
  { id: "c2", name: "Dog", color: "#00ff00" },
  { id: "c3", name: "Bird", color: "#0000ff" },
];
const applied = [];
const dialog = () => document.body.querySelector("dialog");
const open = (over = {}) => mod.openClassMultiDialog({
  classes, counts: { c1: 1500, c2: 3 }, onApply: (ids) => applied.push(ids), ...over,
});
const box = (id) => dialog().querySelector(`[data-class="${id}"]`);
const apply = () => dialog().querySelector(".btn-primary");
const type = (text) => {
  const search = dialog().querySelector(".picker-input");
  search.value = text;
  search.dispatchEvent(new Event("input", { bubbles: true }));
};
const names = () => [...dialog().querySelectorAll(".picker-name")].map((n) => n.textContent);
"""


@needs_node
def test_every_class_is_listed_with_its_count_and_nothing_applies_until_one_is_ticked():
    script = (
        SETUP
        + """
    open();
    return {
      names: names(), counts: [...dialog().querySelectorAll(".picker-count")].map((n) => n.textContent),
      disabled: apply().disabled, emptyHidden: dialog().querySelector("p.muted[hidden]") !== null,
    };
    """
    )
    found = dom_run(MODULE, script)
    assert found["names"] == ["Cat", "Dog", "Bird"]
    assert found["counts"][1:] == ["3", "0"] and found["counts"][0] in ("1,500", "1.500", "1500")
    assert found["disabled"] is True and found["emptyHidden"] is True


@needs_node
def test_classes_selected_on_opening_start_ticked_and_enable_the_button():
    script = (
        SETUP
        + """
    open({ selected: ["c3"] });
    return { ticked: ["c1", "c2", "c3"].map((id) => box(id).checked), disabled: apply().disabled };
    """
    )
    assert dom_run(MODULE, script) == {"ticked": [False, False, True], "disabled": False}


@needs_node
def test_applying_hands_over_the_ticked_ids_in_class_order_and_closes_the_dialog():
    script = (
        SETUP
        + """
    open();
    box("c3").click();
    box("c1").click();
    const enabled = !apply().disabled;
    apply().click();
    return { enabled, applied, gone: dialog() === null };
    """
    )
    assert dom_run(MODULE, script) == {"enabled": True, "applied": [["c1", "c3"]], "gone": True}


@needs_node
def test_unticking_the_last_class_disables_the_button_again_and_applying_does_nothing():
    script = (
        SETUP
        + """
    open();
    box("c2").click();
    box("c2").click();
    apply().click();
    return { disabled: apply().disabled, applied, open: dialog() !== null };
    """
    )
    assert dom_run(MODULE, script) == {"disabled": True, "applied": [], "open": True}


@needs_node
def test_no_more_than_the_filter_limit_of_classes_can_be_ticked():
    script = (
        SETUP
        + """
    const many = Array.from({ length: 52 }, (_, i) => ({ id: `k${i}`, name: `Class ${i}`,
      color: "#123456" }));
    open({ classes: many });
    many.forEach((item) => box(item.id).click());
    apply().click();
    return { size: applied[0].length, first: applied[0][0] };
    """
    )
    assert dom_run(MODULE, script) == {"size": 50, "first": "k0"}


@needs_node
def test_searching_narrows_the_list_and_shows_a_message_when_nothing_matches():
    script = (
        SETUP
        + """
    open();
    type("bi");
    const narrowed = names();
    type("zzz");
    const none = { names: names(), hidden: dialog().querySelectorAll("p.muted")[1].hidden };
    type("");
    return { narrowed, none, all: names().length, hidden: dialog().querySelectorAll("p.muted")[1].hidden };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {"narrowed": ["Bird"], "none": {"names": [], "hidden": False}, "all": 3, "hidden": True}


@needs_node
def test_enter_in_the_search_box_ticks_the_first_class_shown():
    script = (
        SETUP
        + """
    open();
    type("dog");
    const key = new Event("keydown", { bubbles: true, cancelable: true });
    key.key = "Enter";
    dialog().querySelector(".picker-input").dispatchEvent(key);
    return { ticked: box("c2").checked, prevented: key.defaultPrevented, disabled: apply().disabled };
    """
    )
    assert dom_run(MODULE, script) == {"ticked": True, "prevented": True, "disabled": False}


@needs_node
def test_cancel_closes_the_dialog_without_applying():
    script = (
        SETUP
        + """
    open({ selected: ["c1"] });
    dialog().querySelector(".btn-secondary").click();
    return { applied, gone: dialog() === null };
    """
    )
    assert dom_run(MODULE, script) == {"applied": [], "gone": True}
