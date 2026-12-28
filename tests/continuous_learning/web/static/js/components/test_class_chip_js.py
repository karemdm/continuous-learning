from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "class-chip.js")


@needs_node
def test_the_text_colour_is_black_on_light_colours_and_white_on_dark_ones():
    script = """
    return ["#ffffff", "#ffff00", "#000000", "#0000ff", "#7f7f7f", "#1a1a80"].map(mod.onColor);
    """
    found = dom_run(MODULE, script)
    assert found == ["#000000", "#000000", "#ffffff", "#ffffff", "#000000", "#ffffff"]


@needs_node
def test_the_swatch_carries_the_colour_and_is_hidden_from_assistive_technology():
    script = """
    const swatch = mod.classSwatch({ color: "#ff0000" }, "class-swatch-lg");
    const plain = mod.classSwatch({ color: "#00ff00" });
    return {
      tag: swatch.localName, classes: swatch.className, plain: plain.className,
      hidden: swatch.getAttribute("aria-hidden"), color: swatch.style.cssText,
    };
    """
    found = dom_run(MODULE, script)
    assert found == {
        "tag": "span",
        "classes": "class-swatch class-swatch-lg",
        "plain": "class-swatch",
        "hidden": "true",
        "color": "--c: #ff0000",
    }


@needs_node
def test_the_chip_holds_a_swatch_and_the_class_name_as_text():
    script = """
    const chip = mod.classChip({ name: "Cat", color: "#123456" });
    return {
      tag: chip.localName, classes: chip.className, text: chip.textContent,
      name: chip.querySelector(".class-chip-name").textContent,
      swatches: chip.querySelectorAll(".class-swatch").length, color: chip.style.cssText,
    };
    """
    found = dom_run(MODULE, script)
    assert found == {
        "tag": "span",
        "classes": "class-chip",
        "text": "Cat",
        "name": "Cat",
        "swatches": 1,
        "color": "--c: #123456",
    }


@needs_node
def test_the_palette_is_read_from_the_tokens_lowercased_and_skips_the_empty_ones():
    script = """
    const tokens = { "--class-1": " #FF0000 ", "--class-2": "", "--class-3": "#00FF00",
      "--class-12": "#0000FF" };
    globalThis.getComputedStyle = () => ({ getPropertyValue: (name) => tokens[name] ?? "" });
    return mod.paletteColors();
    """
    assert dom_run(MODULE, script) == ["#ff0000", "#00ff00", "#0000ff"]


@needs_node
def test_only_the_seeded_defect_of_an_anomaly_type_is_shown_in_the_language_of_the_screen():
    script = """
    const defect = mod.shownClassName({ name: "Defect", type: "anomaly" });
    return [
      defect !== "Defect",
      mod.shownClassName({ name: "Defect", type: "classification" }),
      mod.shownClassName({ name: "Normal", type: "anomaly" }),
      mod.shownClassName({ name: "Scratch", type: "anomaly" }),
    ];
    """
    assert dom_run(MODULE, script) == [True, "Defect", "Normal", "Scratch"]


@needs_node
def test_a_shown_class_is_a_copy_named_as_the_screen_shows_it_and_the_stored_class_is_kept():
    script = """
    const seeded = { id: "a", name: "Defect", type: "anomaly", color: "#112233" };
    const copy = mod.shownClass(seeded);
    return [copy.name === mod.shownClassName(seeded), copy.color, seeded.name, copy !== seeded];
    """
    assert dom_run(MODULE, script) == [True, "#112233", "Defect", True]
