/**
 * The model picker: four steps (what to find, which family, which size, which parameters), the summary of the
 * choice on top and a "Reset" that goes back to the defaults of the device. Everything that cannot be chosen is
 * shown disabled with the reason written beside it (not installed, licence, not enough examples, a device it does
 * not run on, a functionality that arrives later). The defaults follow the device named by `setDevice`.
 * @module components/model-picker
 */

import { el } from "../shell/dom.js";
import { FUNCTIONALITIES, changedParams, defaultsFor, localized, offered, unavailableReason } from "../shell/families.js";
import { t } from "../shell/i18n.js";
import { createParamForm } from "./param-form.js";

const REASON_TEXT = {
  needs_extra: "ui.models.reason.needs_extra",
  no_device: "ui.models.reason.no_device",
  licence: "ui.models.reason.licence",
  few_examples: "ui.models.reason.few_examples",
  device_no: "ui.models.reason.device_no",
};
const SPEED_TEXT = { good: "ui.models.speed.good", slow: "ui.models.speed.slow" };
const MATURITY_TEXT = { proven: "ui.models.maturity.proven", practical: "ui.models.maturity.practical", experimental: "ui.models.maturity.experimental" };
const APPROACH_TEXT = { memory: "ui.models.approach.memory", finetune: "ui.models.approach.finetune" };
const APPROACH_ORDER = { memory: 0, finetune: 1 };

/**
 * Say why a family cannot be used on the chosen device, or null.
 * @param {Object} family - a family of the catalogue.
 * @param {Object|null} state - the learn state of the type.
 * @param {string} kind - the kind of the chosen device.
 * @returns {string|null} the sentence, or null when it can be used.
 */
export function familyReason(family, state, kind) {
  const found = unavailableReason(family, state) ?? (family.devices?.[kind] === "no" ? { key: "device_no", params: { device: kind } } : null);
  return found === null ? null : t(REASON_TEXT[found.key], found.params);
}

/**
 * Order the families: the ones that learn at once first, then the fine-tuning ones, each by name.
 * @param {Array<Object>} families - the families of one functionality.
 * @returns {Array<Object>} a sorted copy.
 */
export function sortFamilies(families) {
  return [...families].sort((a, b) => (APPROACH_ORDER[a.approach] ?? 9) - (APPROACH_ORDER[b.approach] ?? 9) || a.id.localeCompare(b.id));
}

/**
 * Create the picker.
 * @param {Object} options - how it works.
 * @param {Array<Object>} options.catalogue - the annotation types (`GET /api/types`: `{id, available}`).
 * @param {string} options.type - the annotation type worked on (its functionality is the one chosen).
 * @param {Array<Object>} options.families - the answer of `GET /api/families`.
 * @param {Object|null} options.state - the learn state of the type (examples per class).
 * @param {string} options.kind - the kind of the chosen device ("cpu", "mps" or "cuda").
 * @param {Function} options.onChange - called with no argument after the choice changed.
 * @returns {{element: HTMLElement, choice: Function, valid: Function, setDevice: Function, family: Function}} the
 *   picker; `choice()` gives `{family, variant, params, defaults}`; `valid()` checks the parameters; `setDevice(kind)`
 *   moves the defaults to another kind of device; `family()` is the family chosen (or null when none can be used).
 */
export function createModelPicker({ catalogue, type, families, state, kind: startKind, onChange }) {
  let kind = startKind;
  const list = sortFamilies(offered(families, type));
  let family = list.find((item) => familyReason(item, state, kind) === null) ?? null;
  let variant = family ? defaultsFor(family, kind).variant : "";
  let form = null;

  const summary = el("p", { class: "picker-summary", "aria-live": "polite" });
  const reset = el("button", { type: "button", class: "btn btn-ghost btn-sm", text: t("ui.models.picker.reset"), onclick: () => choose(family?.id ?? null, true) });
  const top = el("div", { class: "picker-top" }, summary, reset);
  const stepKind = el("div", { class: "picker-step" });
  const stepFamily = el("div", { class: "picker-step" });
  const stepSize = el("div", { class: "picker-step" });
  const stepParams = el("div", { class: "picker-step" });
  const element = el("div", { class: "picker" }, top, stepKind, stepFamily, stepSize, stepParams);

  /**
   * Make a numbered heading of a step.
   * @param {number} number - the step number.
   * @param {string} key - the text key of its title.
   * @param {string} id - the id of the heading.
   * @returns {HTMLElement} the heading.
   */
  function heading(number, key, id) {
    return el("h3", { class: "picker-heading", id }, el("span", { class: "picker-number", "aria-hidden": "true", text: String(number) }), el("span", { text: t(key) }));
  }

  /**
   * Draw the functionality step: one segment per functionality, the ones with no family disabled, and a line that
   * says why.
   */
  function drawKind() {
    const available = new Set(catalogue.filter((item) => item.available).map((item) => item.id));
    const buttons = FUNCTIONALITIES.map((id) => {
      const usable = available.has(id) && offered(families, id).length > 0;
      const button = el("button", { type: "button", role: "radio", "aria-label": t(`ui.type.${id}.chip`), "aria-checked": String(id === type), "aria-disabled": usable ? null : "true", "aria-pressed": null, title: usable ? null : t("ui.models.picker.later"), text: t(`ui.type.${id}.chip`) });
      return button;
    });
    const later = FUNCTIONALITIES.filter((id) => id !== type).map((id) => t(`ui.type.${id}.chip`));
    stepKind.replaceChildren(heading(1, "ui.models.step.functionality", "pick-kind"), el("div", { class: "segmented", role: "radiogroup", "aria-labelledby": "pick-kind" }, ...buttons), el("p", { class: "muted picker-note", text: t("ui.models.picker.later_list", { names: later.join(", ") }) }));
  }

  /**
   * Draw one row of the family step.
   * @param {Object} item - the family.
   * @returns {HTMLElement} the row.
   */
  function familyRow(item) {
    const reason = familyReason(item, state, kind);
    const input = el("input", { type: "radio", name: "pick-family", id: `pick-family-${item.id}`, value: item.id, disabled: reason !== null, "aria-labelledby": `pick-family-${item.id}-name`, "aria-describedby": `pick-family-${item.id}-text` });
    input.checked = family?.id === item.id;
    input.addEventListener("change", () => choose(item.id, true));
    const speed = item.devices?.[kind];
    const badges = el("span", { class: "picker-badges" }, el("span", { class: "badge" }, t(APPROACH_TEXT[item.approach] ?? "ui.models.approach.memory")), speed in SPEED_TEXT ? el("span", { class: `badge ${speed === "good" ? "badge-ok" : "badge-warn"}`, text: t(SPEED_TEXT[speed]) }) : null, el("span", { class: "badge", text: t(MATURITY_TEXT[item.maturity] ?? "ui.models.maturity.practical") }));
    return el("label", { class: "pick-row", for: input.id }, input, el("span", { class: "pick-body", id: `pick-family-${item.id}-text` }, el("span", { class: "pick-name", id: `pick-family-${item.id}-name`, text: localized(item.name) }), badges, el("span", { class: "muted pick-text", text: localized(item.summary) }), el("span", { class: "muted pick-meta", text: t("ui.models.picker.licence", { code: item.licence?.code ?? "", weights: item.licence?.weights ?? "" }) }), reason ? el("span", { class: "pick-reason", text: reason }) : null));
  }

  /**
   * Draw one row of the size step.
   * @param {Object} item - the variant of the family.
   * @returns {HTMLElement} the row.
   */
  function sizeRow(item) {
    const input = el("input", { type: "radio", name: "pick-size", id: `pick-size-${item.id}`, value: item.id, "aria-labelledby": `pick-size-${item.id}-name` });
    input.checked = variant === item.id;
    input.addEventListener("change", () => {
      variant = item.id;
      drawSummary();
      onChange();
    });
    const recommended = defaultsFor(family, kind).variant === item.id;
    return el("label", { class: "pick-row pick-row-small", for: input.id }, input, el("span", { class: "pick-body" }, el("span", { class: "pick-name", id: `pick-size-${item.id}-name`, text: item.label }), el("span", { class: "muted pick-meta", text: t("ui.models.picker.size_params", { millions: item.params_m }) }), recommended ? el("span", { class: "badge badge-brand", text: t("ui.models.picker.recommended") }) : null));
  }

  /**
   * Draw the summary line of the choice.
   */
  function drawSummary() {
    const variantLabel = family?.variants.find((item) => item.id === variant)?.label;
    const parts = [t(`ui.type.${type}.chip`), family ? localized(family.name) : null, variantLabel];
    summary.textContent = parts.filter(Boolean).join("  ›  ");
  }

  /**
   * Choose a family (the first choice, a click, or Reset) and draw the steps that depend on it.
   * @param {string|null} id - the family id.
   * @param {boolean} defaults - take the defaults of the device (a new choice or Reset).
   * @param {boolean} [keepForm=false] - keep the form of the parameters (the device changed, not the family).
   * @param {boolean} [notify=true] - tell `onChange` (not at the first drawing, when the caller is still being built).
   */
  function choose(id, defaults, keepForm = false, notify = true) {
    family = list.find((item) => item.id === id) ?? null;
    if (defaults && family) {
      variant = defaultsFor(family, kind).variant;
    }
    stepFamily.replaceChildren(heading(2, "ui.models.step.family", "pick-family"), el("div", { class: "pick-list", role: "radiogroup", "aria-labelledby": "pick-family" }, ...list.map(familyRow)));
    if (list.length === 0) {
      stepFamily.append(el("p", { class: "muted", text: t("ui.models.picker.none") }));
    }
    stepSize.replaceChildren(heading(3, "ui.models.step.size", "pick-size"), family ? el("div", { class: "pick-list", role: "radiogroup", "aria-labelledby": "pick-size" }, ...family.variants.map(sizeRow)) : el("p", { class: "muted", text: t("ui.models.picker.pick_family") }));
    if (keepForm && form && family) {
      form.reset(defaultsFor(family, kind).params);
    } else {
      form = family ? createParamForm({ schema: family.params, defaults: defaultsFor(family, kind).params, idPrefix: `param-${family.id}`, onChange }) : null;
    }
    stepParams.replaceChildren(heading(4, "ui.models.step.params", "pick-params"), form ? form.element : el("p", { class: "muted", text: t("ui.models.picker.pick_family") }));
    drawSummary();
    if (notify) {
      onChange();
    }
  }

  drawKind();
  choose(family?.id ?? null, true, false, false);

  return {
    element,
    family: () => family,
    choice: () => {
      const defaults = family ? defaultsFor(family, kind) : { variant: "", params: {} };
      return { family: family?.id ?? null, variant, params: form ? changedParams(form.values(), defaults.params) : {}, defaults: defaults.params };
    },
    valid: () => form !== null && form.valid(),
    setDevice: (next) => {
      if (next === kind) {
        return;
      }
      kind = next;
      const keep = family && familyReason(family, state, kind) === null ? family : list.find((item) => familyReason(item, state, kind) === null);
      choose(keep?.id ?? family?.id ?? null, true, keep?.id === family?.id);
    },
  };
}
