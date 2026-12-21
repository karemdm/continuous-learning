from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "anomaly-region.js")

SETUP = """
const layer = document.createElement("div");
const seen = [];
const blocked = [];
const make = (projectId = "p1") => mod.createAnomalyRegion({
  projectId, layer, onChange: (state) => seen.push(state), onBlocked: (text) => blocked.push(text),
});
const picture = () => layer.querySelector("img");
"""


@needs_node
def test_the_region_is_on_by_default_and_hidden_until_an_image_with_a_mask_arrives():
    script = (
        SETUP
        + """
    const region = make();
    return { on: region.isOn(), hidden: picture().hidden, inLayer: picture().parentNode === layer };
    """
    )
    assert dom_run(MODULE, script) == {"on": True, "hidden": True, "inLayer": True}


@needs_node
def test_an_image_with_a_mask_shows_its_region_and_reports_the_control_as_available():
    script = (
        SETUP
        + """
    const region = make("p1");
    region.setImage({ id: "i7", masks: 2 });
    return { src: picture().src, hidden: picture().hidden, last: seen.at(-1) };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {
        "src": "/api/projects/p1/images/i7/defect-region.png",
        "hidden": False,
        "last": {"on": True, "available": True, "empty": False},
    }


@needs_node
def test_an_image_without_a_mask_or_no_image_keeps_the_region_hidden_and_unavailable():
    script = (
        SETUP
        + """
    const region = make();
    region.setImage({ id: "i1", masks: 0 });
    const plain = { hidden: picture().hidden, last: seen.at(-1) };
    region.setImage(null);
    return { plain, none: { hidden: picture().hidden, last: seen.at(-1) } };
    """
    )
    found = dom_run(MODULE, script)
    unavailable = {"hidden": True, "last": {"on": True, "available": False, "empty": False}}
    assert found == {"plain": unavailable, "none": unavailable}


@needs_node
def test_toggling_hides_the_region_and_the_choice_is_remembered_for_the_project():
    script = (
        SETUP
        + """
    const region = make("p2");
    region.setImage({ id: "i1", masks: 1 });
    region.toggle();
    const off = { on: region.isOn(), hidden: picture().hidden };
    const again = make("p2");
    const kept = again.isOn();
    const other = make("p3").isOn();
    region.toggle();
    return { off, kept, other, back: region.isOn() };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {"off": {"on": False, "hidden": True}, "kept": False, "other": True, "back": True}


@needs_node
def test_toggling_on_an_image_without_a_mask_changes_nothing_and_says_why():
    script = (
        SETUP
        + """
    const region = make();
    region.setImage({ id: "i1", masks: 0 });
    region.toggle();
    return { on: region.isOn(), blocked };
    """
    )
    assert dom_run(MODULE, script) == {"on": True, "blocked": ["ui.anomaly.region.none"]}


@needs_node
def test_a_region_picture_that_fails_to_load_marks_the_control_unavailable():
    script = (
        SETUP
        + """
    const region = make();
    region.setImage({ id: "i1", masks: 1 });
    picture().dispatchEvent(new Event("error"));
    region.toggle();
    return { hidden: picture().hidden, last: seen.at(-1), blocked };
    """
    )
    found = dom_run(MODULE, script)
    assert found == {
        "hidden": True,
        "last": {"on": True, "available": False, "empty": False},
        "blocked": ["ui.anomaly.region.none"],
    }


@needs_node
def test_a_mask_that_marks_nothing_is_reported_empty_and_said_when_asked_for():
    script = (
        SETUP
        + """
    const region = mod.createAnomalyRegion({
      projectId: "p1", layer, onChange: (state) => seen.push(state), onBlocked: (text) => blocked.push(text),
      readsBlank: () => true,
    });
    region.setImage({ id: "i1", masks: 1 });
    picture().dispatchEvent(new Event("load"));
    const quiet = [...blocked];  // shown by default: nothing is said
    region.toggle();
    region.toggle();  // on again: the same picture, already known to mark nothing
    return { quiet, last: seen.at(-1), blocked };
    """
    )
    assert dom_run(MODULE, script) == {
        "quiet": [],
        "last": {"on": True, "available": True, "empty": True},
        "blocked": ["ui.anomaly.region.empty"],
    }


@needs_node
def test_a_mask_that_marks_something_is_not_empty():
    script = (
        SETUP
        + """
    const region = mod.createAnomalyRegion({
      projectId: "p1", layer, onChange: (state) => seen.push(state), onBlocked: (text) => blocked.push(text),
      readsBlank: () => false,
    });
    region.setImage({ id: "i1", masks: 1 });
    picture().dispatchEvent(new Event("load"));
    return { last: seen.at(-1), blocked };
    """
    )
    assert dom_run(MODULE, script) == {"last": {"on": True, "available": True, "empty": False}, "blocked": []}
