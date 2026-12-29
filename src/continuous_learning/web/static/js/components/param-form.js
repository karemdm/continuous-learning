/**
 * The form of the parameters of a family, drawn from its JSON-Schema subset: a number field, a choice list or a
 * checkbox for each parameter, with the label, the help and the text of each choice (`x-enum-labels`) in the
 * language of the interface. The advanced parameters are folded in a "More options" section. Each field shows the
 * value its default is on the chosen device and says what is wrong with a value next to it, so a request with a
 * bad value is never sent. A parameter used only with a value of another (`x-only-with`) is disabled until that
 * value is chosen; its help says which.
 * @module components/param-form
 */

import { el } from "../shell/dom.js";
import { fieldText, localized, optionLabel, paramInUse, paramProblem, splitParams, typedValue } from "../shell/families.js";
import { t } from "../shell/i18n.js";

const PROBLEM_TEXT = {
  required: "ui.models.param.required",
  whole: "ui.models.param.whole",
  min: "ui.models.param.min",
  max: "ui.models.param.max",
  choice: "ui.models.param.choice",
};

/**
 * Build the control of one parameter.
 * @param {string} name - the parameter name.
 * @param {Object} spec - its spec.
 * @param {*} value - the value to start with.
 * @param {string} id - the id of the control.
 * @returns {HTMLElement} an `<input>` or a `<select>`.
 */
function control(name, spec, value, id) {
  if (spec.type === "boolean") {
    const box = el("input", { type: "checkbox", id });
    box.checked = Boolean(value);
    return box;
  }
  if (spec.enum) {
    const select = el("select", { class: "input", id }, ...spec.enum.map((option) => el("option", { value: String(option), text: optionLabel(spec, option) })));
    select.value = String(value);
    return select;
  }
  const step = spec.type === "integer" ? "1" : String(spec["x-step"] ?? "any");
  const placeholder = spec["x-auto"] ? t("ui.models.param.auto") : undefined;
  return el("input", { class: "input", id, type: "number", inputmode: "decimal", step, min: spec.minimum, max: spec.maximum, placeholder, value: fieldText(value) });
}

/**
 * Read a control.
 * @param {HTMLElement} node - the control.
 * @returns {string|boolean} its raw value.
 */
function raw(node) {
  return node.type === "checkbox" ? node.checked : node.value;
}

/**
 * Build the row of one parameter.
 * @param {Object} s - the state of the form.
 * @param {[string, Object]} entry - name and spec.
 * @returns {HTMLElement} the field.
 */
function field(s, [name, spec]) {
  const id = `${s.idPrefix}-${name}`;
  const input = control(name, spec, s.current[name] ?? spec.default, id);
  const error = el("p", { class: "field-error", id: `${id}-error`, role: "alert" });
  const note = el("span", { class: "muted param-default" });
  const help = localized(spec["x-help"]);
  input.setAttribute("aria-describedby", `${id}-help ${id}-error`);
  input.addEventListener("input", () => {
    s.touched.add(name);
    show(s, name);
    follow(s);
    s.onChange();
  });
  const label = el("label", { class: spec.type === "boolean" ? "check" : "field-label param-label", for: id }, spec.type === "boolean" ? input : null, el("span", { text: localized(spec["x-label"]) || name }));
  const row = el("div", { class: `field param-field${spec.type === "boolean" ? " param-field-check" : ""}` }, label, spec.type === "boolean" ? null : input, help ? el("p", { class: "muted param-help", id: `${id}-help`, text: help }) : el("span", { id: `${id}-help`, hidden: true }), note, error);
  s.fields.set(name, { spec, input, error, note });
  show(s, name);
  return row;
}

/**
 * Disable each parameter whose `x-only-with` is not met by the values chosen now, and enable it again when it is.
 * @param {Object} s - the state of the form.
 */
function follow(s) {
  const values = currentValues(s);
  for (const { spec, input } of s.fields.values()) {
    input.disabled = !paramInUse(spec, values);
  }
}

/**
 * Read the typed values of the form.
 * @param {Object} s - the state of the form.
 * @returns {Object} the values by name.
 */
function currentValues(s) {
  return Object.fromEntries([...s.fields].map(([name, { spec, input }]) => [name, typedValue(spec, raw(input))]));
}

/**
 * Show the problem of a parameter (or clear it) and what its default is.
 * @param {Object} s - the state of the form.
 * @param {string} name - the parameter.
 * @returns {boolean} true when the value is fine.
 */
function show(s, name) {
  const { spec, input, error, note } = s.fields.get(name);
  const problem = paramProblem(spec, raw(input));
  error.textContent = problem ? t(PROBLEM_TEXT[problem.code], problem.params) : "";
  input.toggleAttribute("aria-invalid", problem !== null);
  const standard = s.current[name] ?? spec.default;
  const differs = String(raw(input)) !== fieldText(standard) && spec.type !== "boolean";
  note.textContent = differs ? t("ui.models.param.default", { value: optionLabel(spec, standard) }) : "";
  return problem === null;
}

/**
 * Check every value, show the problems and put the focus on the first wrong one (opening "More options" for it).
 * @param {Object} s - the state of the form.
 * @returns {boolean} true when every value is fine.
 */
function valid(s) {
  let first = null;
  for (const name of s.fields.keys()) {
    if (!show(s, name) && first === null) {
      first = name;
    }
  }
  if (first !== null) {
    s.folded.open = s.folded.open || s.advanced.some(([name]) => name === first);
    s.fields.get(first).input.focus();
  }
  return first === null;
}

/**
 * Put the defaults of another device back, keeping what the person changed on purpose.
 * @param {Object} s - the state of the form.
 * @param {Object} next - the defaults on that device, by name.
 */
function reset(s, next) {
  s.current = next;
  for (const [name, { spec, input }] of s.fields) {
    if (s.touched.has(name)) {
      show(s, name);
      continue;
    }
    const value = next[name] ?? spec.default;
    if (input.type === "checkbox") {
      input.checked = Boolean(value);
    } else {
      input.value = fieldText(value);
    }
    show(s, name);
  }
  follow(s);
}

/**
 * Put values the person chose before into the form, each one kept as chosen on purpose.
 * @param {Object} s - the state of the form.
 * @param {Object} values - the values by name (a name the family does not have is left out).
 */
function restore(s, values) {
  for (const [name, value] of Object.entries(values)) {
    const found = s.fields.get(name);
    if (!found) {
      continue;
    }
    if (found.input.type === "checkbox") {
      found.input.checked = Boolean(value);
    } else {
      found.input.value = fieldText(value);
    }
    s.touched.add(name);
    show(s, name);
  }
  follow(s);
}

/**
 * Create the form.
 * @param {Object} options - how it works.
 * @param {Object} options.schema - the `params` of the family.
 * @param {Object} options.defaults - the defaults on the chosen device, by name.
 * @param {string} options.idPrefix - a prefix that keeps the ids of the controls unique.
 * @param {Function} options.onChange - called after any change.
 * @returns {{element: HTMLElement, values: Function, valid: Function, reset: Function, restore: Function}} the form,
 *   `values()` (the typed values by name), `valid()` (false and the problems shown when a value is wrong),
 *   `reset(defaults)` (put the defaults of another device back, keeping what the person changed on purpose) and
 *   `restore(values)` (put the values of an earlier run back as chosen on purpose).
 */
export function createParamForm({ schema, defaults, idPrefix, onChange }) {
  const { basic, advanced } = splitParams(schema);
  const s = { idPrefix, onChange, advanced, fields: new Map(), touched: new Set(), current: defaults };
  s.folded = el("details", { class: "param-more" }, el("summary", { text: t("ui.models.param.more") }), el("div", { class: "param-grid" }, ...advanced.map((entry) => field(s, entry))));
  const element = el("div", { class: "param-form" }, el("div", { class: "param-grid" }, ...basic.map((entry) => field(s, entry))), advanced.length > 0 ? s.folded : null);
  follow(s);
  return {
    element,
    values: () => currentValues(s),
    valid: () => valid(s),
    reset: (next) => reset(s, next),
    restore: (values) => restore(s, values),
  };
}
