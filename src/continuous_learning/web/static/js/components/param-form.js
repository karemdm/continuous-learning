/**
 * The form of the parameters of a family, drawn from its JSON-Schema subset: a number field, a choice list or a
 * checkbox for each parameter, with the label, the help and the text of each choice (`x-enum-labels`) in the
 * language of the interface. The advanced parameters are folded in a "More options" section. Each field shows the
 * value its default is on the chosen device and says what is wrong with a value next to it, so a request with a
 * bad value is never sent.
 * @module components/param-form
 */

import { el } from "../shell/dom.js";
import { localized, optionLabel, paramProblem, splitParams, typedValue } from "../shell/families.js";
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
  const step = spec.type === "integer" ? "1" : "any";
  return el("input", { class: "input", id, type: "number", inputmode: "decimal", step, min: spec.minimum, max: spec.maximum, value: String(value) });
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
 * Create the form.
 * @param {Object} options - how it works.
 * @param {Object} options.schema - the `params` of the family.
 * @param {Object} options.defaults - the defaults on the chosen device, by name.
 * @param {string} options.idPrefix - a prefix that keeps the ids of the controls unique.
 * @param {Function} options.onChange - called after any change.
 * @returns {{element: HTMLElement, values: Function, valid: Function, reset: Function}} the form, `values()` (the
 *   typed values by name), `valid()` (false and the problems shown when a value is wrong) and `reset(defaults)`
 *   (put the defaults of another device back, keeping what the person changed on purpose).
 */
export function createParamForm({ schema, defaults, idPrefix, onChange }) {
  const { basic, advanced } = splitParams(schema);
  const fields = new Map();
  const touched = new Set();
  let current = defaults;

  /**
   * Build the row of one parameter.
   * @param {[string, Object]} entry - name and spec.
   * @returns {HTMLElement} the field.
   */
  function field([name, spec]) {
    const id = `${idPrefix}-${name}`;
    const input = control(name, spec, current[name] ?? spec.default, id);
    const error = el("p", { class: "field-error", id: `${id}-error`, role: "alert" });
    const note = el("span", { class: "muted param-default" });
    const help = localized(spec["x-help"]);
    input.setAttribute("aria-describedby", `${id}-help ${id}-error`);
    input.addEventListener("input", () => {
      touched.add(name);
      show(name);
      onChange();
    });
    const label = el("label", { class: spec.type === "boolean" ? "check" : "field-label param-label", for: id }, spec.type === "boolean" ? input : null, el("span", { text: localized(spec["x-label"]) || name }));
    const row = el("div", { class: `field param-field${spec.type === "boolean" ? " param-field-check" : ""}` }, label, spec.type === "boolean" ? null : input, help ? el("p", { class: "muted param-help", id: `${id}-help`, text: help }) : el("span", { id: `${id}-help`, hidden: true }), note, error);
    fields.set(name, { spec, input, error, note });
    show(name);
    return row;
  }

  /**
   * Show the problem of a parameter (or clear it) and what its default is.
   * @param {string} name - the parameter.
   * @returns {boolean} true when the value is fine.
   */
  function show(name) {
    const { spec, input, error, note } = fields.get(name);
    const problem = paramProblem(spec, raw(input));
    error.textContent = problem ? t(PROBLEM_TEXT[problem.code], problem.params) : "";
    input.toggleAttribute("aria-invalid", problem !== null);
    const standard = current[name] ?? spec.default;
    note.textContent = String(raw(input)) !== String(standard) && spec.type !== "boolean" ? t("ui.models.param.default", { value: String(standard) }) : "";
    return problem === null;
  }

  const folded = el("details", { class: "param-more" }, el("summary", { text: t("ui.models.param.more") }), el("div", { class: "param-grid" }, ...advanced.map(field)));
  const element = el("div", { class: "param-form" }, el("div", { class: "param-grid" }, ...basic.map(field)), advanced.length > 0 ? folded : null);

  return {
    element,
    values: () => Object.fromEntries([...fields].map(([name, { spec, input }]) => [name, typedValue(spec, raw(input))])),
    valid: () => {
      let first = null;
      for (const name of fields.keys()) {
        if (!show(name) && first === null) {
          first = name;
        }
      }
      if (first !== null) {
        folded.open = folded.open || advanced.some(([name]) => name === first);
        fields.get(first).input.focus();
      }
      return first === null;
    },
    reset: (next) => {
      current = next;
      for (const [name, { spec, input }] of fields) {
        if (touched.has(name)) {
          show(name);
          continue;
        }
        const value = next[name] ?? spec.default;
        if (input.type === "checkbox") {
          input.checked = Boolean(value);
        } else {
          input.value = String(value);
        }
        show(name);
      }
    },
  };
}
