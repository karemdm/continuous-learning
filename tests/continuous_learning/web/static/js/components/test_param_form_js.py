# ruff: noqa: E501 (lines of JavaScript)
from tests.continuous_learning.web.dom_stub import dom_run
from tests.continuous_learning.web.page_helpers import needs_node

MODULE = ("components", "param-form.js")

PAGE = """
const proto = Object.getPrototypeOf(document.createElement("div"));
const setAttribute = proto.setAttribute;
proto.setAttribute = function (name, value) {
  setAttribute.call(this, name, value);
  if (name === "value") this.value = String(value);
};
const schema = { properties: {
  epochs: { type: "integer", minimum: 1, maximum: 100, default: 10, "x-label": { en: "Epochs" }, "x-help": { en: "How long" } },
  mode: { type: "string", enum: ["a", "b"], default: "a", "x-enum-labels": { b: { en: "Bee" } } },
  augment: { type: "boolean", default: true },
  rate: { type: "number", minimum: 0, default: 0.5, "x-advanced": true },
} };
let changes = 0;
const build = (defaults = { epochs: 20 }) => {
  const form = mod.createParamForm({ schema, defaults, idPrefix: "f", onChange: () => { changes += 1; } });
  document.body.append(form.element);
  const get = (name) => form.element.querySelector(`#f-${name}`);
  const type = (name, value) => { get(name).value = value; get(name).dispatchEvent(new Event("input")); };
  const error = (name) => form.element.querySelector(`#f-${name}-error`).textContent;
  return { form, get, type, error };
};
"""


@needs_node
def test_the_form_has_a_control_for_each_parameter_and_folds_the_advanced_ones():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { form, get } = build();
        const more = form.element.querySelector("details");
        return { types: ["epochs", "mode", "augment", "rate"].map((n) => get(n).tagName + ":" + (get(n).type || "")),
          advancedInside: more.querySelector("#f-rate") !== null, basicOutside: more.querySelector("#f-epochs") === null,
          label: form.element.querySelector("label span").textContent, help: form.element.querySelector("#f-epochs-help").textContent,
          options: get("mode").querySelectorAll("option").map((o) => o.textContent) };
        """,
    )
    assert shown["types"] == ["INPUT:number", "SELECT:", "INPUT:checkbox", "INPUT:number"]
    assert shown["advancedInside"] is True and shown["basicOutside"] is True
    assert shown["label"] == "Epochs" and shown["help"] == "How long"
    assert shown["options"] == ["a", "Bee"]


@needs_node
def test_a_form_without_advanced_parameters_has_no_more_options_section():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const small = mod.createParamForm({ schema: { properties: { n: { type: "integer", default: 1 } } },
          defaults: {}, idPrefix: "s", onChange: () => {} });
        return small.element.querySelector("details");
        """,
    )
    assert shown is None


@needs_node
def test_values_come_back_typed_starting_from_the_defaults_of_the_device():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { form, type, get } = build({ epochs: 20, augment: false });
        const start = form.values();
        type("epochs", "7");
        get("augment").checked = true;
        return { start, now: form.values() };
        """,
    )
    assert shown["start"] == {"epochs": 20, "mode": "a", "augment": False, "rate": 0.5}
    assert shown["now"] == {"epochs": 7, "mode": "a", "augment": True, "rate": 0.5}


@needs_node
def test_a_wrong_value_shows_its_problem_marks_the_control_and_a_standard_value_is_noted():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { type, get, error, form } = build();
        const before = { error: error("epochs"), note: form.element.querySelectorAll(".param-default").map((n) => n.textContent) };
        const log = {};
        for (const value of ["", "2.5", "0", "500", "30"]) {
          type("epochs", value);
          log[value] = [error("epochs"), get("epochs").hasAttribute("aria-invalid")];
        }
        return { before, log, changes, note: form.element.querySelector("#f-epochs").parentNode.querySelector(".param-default").textContent };
        """,
    )
    assert shown["before"]["error"] == ""
    assert shown["log"] == {
        "": ["ui.models.param.required", True],
        "2.5": ["ui.models.param.whole", True],
        "0": ["ui.models.param.min", True],
        "500": ["ui.models.param.max", True],
        "30": ["", False],
    }
    assert shown["changes"] == 5 and shown["note"] == "ui.models.param.default"


@needs_node
def test_valid_is_false_while_a_value_is_wrong_and_opens_the_folded_section_for_an_advanced_one():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { form, type, get } = build();
        const good = form.valid();
        type("epochs", "");
        const basicBad = { ok: form.valid(), focus: document.activeElement === get("epochs"), open: form.element.querySelector("details").open ?? false };
        type("epochs", "5");
        type("rate", "-1");
        const advancedBad = { ok: form.valid(), focus: document.activeElement === get("rate"), open: form.element.querySelector("details").open };
        type("rate", "1");
        return { good, basicBad, advancedBad, fixed: form.valid() };
        """,
    )
    assert shown["good"] is True and shown["fixed"] is True
    assert shown["basicBad"] == {"ok": False, "focus": True, "open": False}
    assert shown["advancedBad"] == {"ok": False, "focus": True, "open": True}


@needs_node
def test_reset_puts_the_defaults_of_another_device_back_but_keeps_what_the_person_changed():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { form, type, get } = build({ epochs: 20, mode: "a", augment: true });
        type("epochs", "3");
        form.reset({ epochs: 40, mode: "b", augment: false, rate: 0.9 });
        return { epochs: get("epochs").value, mode: get("mode").value, augment: get("augment").checked, rate: get("rate").value,
          note: get("epochs").parentNode.querySelector(".param-default").textContent };
        """,
    )
    assert shown == {
        "epochs": "3",
        "mode": "b",
        "augment": False,
        "rate": "0.9",
        "note": "ui.models.param.default",
    }


@needs_node
def test_restore_puts_the_values_of_an_earlier_run_back_as_chosen_on_purpose():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const { form, get } = build({ epochs: 20, mode: "a", augment: true });
        form.restore({ epochs: 4, augment: false, other: 1 });
        form.reset({ epochs: 40, augment: true });
        return { epochs: get("epochs").value, augment: get("augment").checked, values: form.values() };
        """,
    )
    assert shown["epochs"] == "4" and shown["augment"] is False and shown["values"]["epochs"] == 4


@needs_node
def test_a_parameter_used_only_with_another_value_is_disabled_until_that_value_is_chosen():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const linked = { properties: {
          turned: { type: "boolean", default: false },
          copies: { type: "integer", enum: [4, 8], default: 4, "x-only-with": { turned: true } },
        } };
        const form = mod.createParamForm({ schema: linked, defaults: {}, idPrefix: "l", onChange: () => {} });
        const box = form.element.querySelector("#l-turned");
        const copies = form.element.querySelector("#l-copies");
        const before = copies.disabled;
        box.checked = true;
        box.dispatchEvent(new Event("input"));
        const on = copies.disabled;
        form.reset({});
        return { before, on, reset: copies.disabled };
        """,
    )
    assert shown == {"before": True, "on": False, "reset": False}


@needs_node
def test_a_number_the_model_may_choose_is_empty_by_default_and_out_of_range_says_so():
    shown = dom_run(
        MODULE,
        PAGE
        + """
        const open = { properties: {
          score: { type: "number", minimum: 0.1, maximum: 0.9, "x-step": 0.05, "x-auto": true, default: null },
        } };
        const form = mod.createParamForm({ schema: open, defaults: { score: null }, idPrefix: "o", onChange: () => {} });
        document.body.append(form.element);
        const input = form.element.querySelector("#o-score");
        const start = { value: input.value, step: input.getAttribute("step"), values: form.values(), valid: form.valid() };
        input.value = "0.25";
        input.dispatchEvent(new Event("input"));
        const typed = form.values().score;
        input.value = "0.95";
        input.dispatchEvent(new Event("input"));
        return { start, typed, valid: form.valid(), error: form.element.querySelector("#o-score-error").textContent };
        """,
    )
    assert shown["start"] == {"value": "", "step": "0.05", "values": {"score": None}, "valid": True}
    assert shown["typed"] == 0.25 and shown["valid"] is False and shown["error"]
