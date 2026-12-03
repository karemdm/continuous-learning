/**
 * The model picker: the annotation type of the project (only when it has two or more), which family, which size and
 * which parameters, with the summary of the choice on top and a "Reset" that goes back to the defaults of the device.
 * The type step follows the type switcher of the top bar: choosing a type here chooses it for the whole project. A
 * family that cannot be chosen is shown disabled with the reason written beside it (not installed, licence, not
 * enough examples, a device it does not run on). The defaults follow the device named by `setDevice`.
 * @module components/model-picker
 */

import { el } from "../shell/dom.js";
import { FINETUNE, changedParams, defaultsFor, groupNetworks, groupOf, licenceChips, localized, offered, orderNetworks, readChoice, recommendedNetwork, shouldGroup, unavailableReason } from "../shell/families.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { createParamForm } from "./param-form.js";

const REASON_TEXT = {
  needs_extra: "ui.models.reason.needs_extra",
  no_device: "ui.models.reason.no_device",
  licence: "ui.models.reason.licence",
  few_examples: "ui.models.reason.few_examples",
  few_boxes: "ui.models.reason.few_boxes",
  not_verified: "ui.models.reason.not_verified",
  device_no: "ui.models.reason.device_no",
  needs_gpu: "ui.models.reason.needs_gpu",
};
const SPEED_TEXT = { good: "ui.models.speed.good", slow: "ui.models.speed.slow", batch: "ui.models.speed.batch" };
const SPEED_ICON = { good: "bolt", slow: "hourglass", batch: "queue" };
const LINE_TEXT = { memory: "ui.models.picker.line.memory", finetune: "ui.models.picker.line.finetune", matching: "ui.models.picker.line.matching" };
const WARNED = new Set(["gated", "research_only", "not_verified"]);
const MATURITY_TEXT = { proven: "ui.models.maturity.proven", practical: "ui.models.maturity.practical", experimental: "ui.models.maturity.experimental" };
const APPROACH_ORDER = { memory: 0, finetune: 1 };

/**
 * Say why a family cannot be used on the chosen device, or null.
 * @param {Object} family - a family of the catalogue.
 * @param {Object|null} state - the learn state of the type.
 * @param {string} kind - the kind of the chosen device.
 * @param {boolean} [gpu] - the computer has a GPU (a family that does not run on the CPU then says it needs one).
 * @param {boolean} [readOnly] - leave out "too few examples": the family can be read and chosen (the choice is
 *   harmless) and the Learn card says the requirement once, so no card repeats it.
 * @returns {string|null} the sentence, or null when it can be used.
 */
export function familyReason(family, state, kind, gpu = true, readOnly = false) {
  const offDevice = family.devices?.[kind] === "no" ? { key: kind === "cpu" && !gpu ? "needs_gpu" : "device_no", params: { device: kind } } : null;
  const unavailable = unavailableReason(family, state);
  const found = (readOnly && /^few_/.test(unavailable?.key ?? "") ? null : unavailable) ?? offDevice;
  return found === null ? null : t(REASON_TEXT[found.key], found.params);
}

const VERDICT_TEXT = { no_clear_difference: "ui.models.advice.verdict.no_clear_difference", better: "ui.models.advice.verdict.better", worse: "ui.models.advice.verdict.worse", not_enough_data: "ui.models.advice.verdict.not_enough_data", not_compared: "ui.models.advice.verdict.not_compared" };

/**
 * Say, on the row of the family the rule names, whether fine-tuning is recommended now (about 50 examples in
 * every class and "No clear difference" between the last two memory versions) and how far the type is from it.
 * @param {Object} item - a family of the catalogue.
 * @param {Object|null} state - the learn state of the type (`advice` from `GET .../models`).
 * @returns {HTMLElement|null} the line, or null for the other families.
 */
export function adviceLine(item, state) {
  const advice = state?.advice;
  if (!advice || advice.family !== item.id) {
    return null;
  }
  if (advice.recommended) {
    return el("span", { class: "pick-meta" }, el("span", { class: "badge badge-brand", text: t("ui.models.picker.recommended") }), " ", el("span", { text: t("ui.models.advice.met", { per_class: advice.examples_per_class }) }));
  }
  const verdict = t(VERDICT_TEXT[advice.verdict] ?? VERDICT_TEXT.not_compared);
  return el("span", { class: "muted pick-meta", text: t("ui.models.advice.rule", { per_class: advice.examples_per_class, smallest: advice.smallest_class, verdict }) });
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
 * Number the steps of the picker: the type step is there only when the project has two or more types, and the
 * family step (the groups of networks) only in the grouped mode; the numbers never skip.
 * @param {number} typeCount - the annotation types of the project.
 * @param {boolean} [grouped] - the networks are shown under families.
 * @returns {{type: number|null, group: number|null, family: number, size: number, params: number}} the number of
 *   each step (`type` and `group` null when skipped; `family` is the network step).
 */
export function stepNumbers(typeCount, grouped = false) {
  let at = 0;
  const type = typeCount >= 2 ? ++at : null;
  const group = grouped ? ++at : null;
  return { type, group, family: at + 1, size: at + 2, params: at + 3 };
}

/** The ways of learning the network filter offers, in order. */
export const WAYS = ["all", "memory", "finetune"];

/**
 * Keep the networks of one way of learning.
 * @param {Array<Object>} networks - the networks of a family.
 * @param {string} way - `all`, `memory` (learns from examples) or `finetune`.
 * @returns {Array<Object>} the networks of that way.
 */
export function networksOfWay(networks, way) {
  if (way === "all") {
    return networks;
  }
  return networks.filter((network) => (network.approach === FINETUNE) === (way === "finetune"));
}

/**
 * Give the item a key moves to in a radio group with a roving tabindex (the arrows go round, Home and End jump).
 * @param {number} count - the items.
 * @param {number} at - the item that has the focus.
 * @param {string} key - the key pressed.
 * @returns {number|null} the item to choose, or null for a key the group does not use.
 */
export function radioMove(count, at, key) {
  const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[key];
  if (step !== undefined) {
    return (at + step + count) % count;
  }
  return { Home: 0, End: count - 1 }[key] ?? null;
}

/**
 * Give the type a key moves to in the type step (the arrows go round, Home and End go to the ends).
 * @param {string[]} ids - the type ids, in order.
 * @param {string} current - the type that has the focus.
 * @param {string} key - the key pressed.
 * @returns {string|null} the type to choose, or null for a key the step does not use.
 */
export function typeAfterKey(ids, current, key) {
  const at = ids.indexOf(current);
  const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[key];
  if (step !== undefined) {
    return ids[(at + step + ids.length) % ids.length];
  }
  return { Home: ids[0], End: ids[ids.length - 1] }[key] ?? null;
}

/**
 * Say how big the sizes of a family are.
 * @param {Object} family - a family of the catalogue.
 * @returns {string} for example "22 to 86 M parameters", or "" when no size is known.
 */
function sizeRange(family) {
  const sizes = (family.variants ?? []).map((variant) => Number(variant.params_m)).filter((value) => Number.isFinite(value) && value > 0);
  const low = Math.min(...sizes);
  const high = Math.max(...sizes);
  return sizes.length === 0 ? "" : low === high ? t("ui.models.picker.size_params", { millions: low }) : t("ui.models.picker.params_range", { low, high });
}

/**
 * Make the badges of a family card: at most two, "Recommended" (soft brand colour, with a check) and the speed on the
 * device (neutral grey, an icon and a word: green and amber are kept for ok and warning, not for a property).
 * @param {Object} family - a family of the catalogue.
 * @param {string} kind - the kind of the chosen device.
 * @param {boolean} [advised] - the rule of the advice recommends this family now.
 * @returns {HTMLElement} the badges (an empty span when there is none).
 */
export function familyChips(family, kind, advised = false) {
  const speed = family.devices?.[kind];
  const recommended = advised || (family.recommended_for ?? []).includes(kind);
  return el(
    "span",
    { class: "picker-badges" },
    recommended ? el("span", { class: "badge badge-brand" }, icon("check"), el("span", { text: t("ui.models.picker.recommended_network") })) : null,
    speed in SPEED_TEXT ? el("span", { class: "badge" }, icon(SPEED_ICON[speed]), el("span", { text: t(SPEED_TEXT[speed]) })) : null,
  );
}

/**
 * Write the one muted line of a family card: the range of sizes, the licence (with its warning, when it has one) and
 * how mature the family is.
 * @param {Object} family - a family of the catalogue.
 * @returns {string} for example "22 to 86 M parameters · Apache-2.0 · Proven".
 */
export function familyMeta(family) {
  const warnings = licenceChips(family).filter((chip) => WARNED.has(chip.key)).map((chip) => t(`ui.models.licence.${chip.key}`, chip.params));
  return [sizeRange(family), family.licence?.code ?? "", ...warnings, t(MATURITY_TEXT[family.maturity] ?? "ui.models.maturity.practical")].filter(Boolean).join(" · ");
}

/**
 * Write the facts line of a network: the range of its sizes in millions of parameters, their names and its licence.
 * @param {Object} family - a network (a family of the catalogue).
 * @returns {string} for example "22 to 86 M parameters · ViT-S/14, ViT-B/14 · Apache-2.0".
 */
export function networkFacts(family) {
  const range = sizeRange(family);
  const names = (family.variants ?? []).map((variant) => variant.label).filter(Boolean).join(", ");
  return [range, names, family.licence?.code ?? ""].filter(Boolean).join(" · ");
}

/**
 * Create the picker.
 * @param {Object} options - how it works.
 * @param {Array<{id: string}>} options.types - the annotation types of the project, in the order of the type switcher.
 * @param {string} options.type - the annotation type worked on (its functionality is the one chosen).
 * @param {Function} options.onType - called with a type id when the person chooses another type in the type step.
 * @param {Array<Object>} options.families - the answer of `GET /api/families`.
 * @param {Object|null} options.state - the learn state of the type (examples per class).
 * @param {string} options.kind - the kind of the chosen device ("cpu", "mps" or "cuda").
 * @param {boolean} [options.gpu] - the computer has a GPU.
 * @param {Function} options.onChange - called with no argument after the choice changed.
 * @param {Object<string, string>} [options.query] - the query of the address (`family`, `network`, `size`): the
 *   choice to start from when it can be used.
 * @param {Function} [options.onPlace] - called with `{group, network, size}` after every change, to keep the choice in
 *   the address.
 * @returns {{element: HTMLElement, choice: Function, valid: Function, setDevice: Function, family: Function}} the
 *   picker; `choice()` gives `{family, variant, params, defaults}`; `valid()` checks the parameters; `setDevice(kind)`
 *   moves the defaults to another kind of device; `family()` is the family chosen (or null when none can be used).
 */
export function createModelPicker({ types, type, families, state, kind: startKind, gpu = true, onType, onChange, query = {}, onPlace = () => undefined }) {
  let kind = startKind;
  const list = sortFamilies(offered(families, type));
  const asked = readChoice(query, list);
  const wanted = list.find((item) => item.id === asked.network && familyReason(item, state, kind, gpu, true) === null) ?? null;
  let family = wanted ?? recommendedNetwork(list, (item) => familyReason(item, state, kind, gpu, true), kind);
  const grouped = shouldGroup(list);
  let group = family ? groupOf(family) : (list[0] ? groupOf(list[0]) : null);
  let way = "all";
  let placing = false;  // the address follows the choice once the person changes it, not at the first drawing
  let variant = family ? defaultsFor(family, kind).variant : "";
  let form = null;
  const numbers = stepNumbers(types.length, grouped);

  const summary = el("p", { class: "picker-summary" });
  const said = el("span", { class: "sr-only", "aria-live": "polite" });
  const reset = el("button", { type: "button", class: "btn btn-ghost btn-sm", text: t("ui.models.picker.reset"), onclick: () => choose(family?.id ?? null, true) });
  const top = el("div", { class: "picker-top" }, summary, said, reset);
  const stepKind = el("div", { class: "picker-step" });
  const stepGroup = el("div", { class: "picker-step", hidden: !grouped });
  const stepFamily = el("div", { class: "picker-step" });
  const stepSize = el("div", { class: "picker-step" });
  const stepParams = el("div", { class: "picker-step" });
  const element = el("div", { class: "picker" }, top, stepKind, stepGroup, stepFamily, stepSize, stepParams);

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
   * Draw the type step: one segment per annotation type of the project, the one worked on checked. Nothing is drawn
   * for a project with one type.
   */
  function drawKind() {
    if (numbers.type === null) {
      stepKind.hidden = true;
      return;
    }
    const ids = types.map((item) => item.id);
    const buttons = ids.map((id) => el("button", { type: "button", role: "radio", "data-type": id, "aria-checked": String(id === type), tabindex: id === type ? "0" : "-1", text: t(`ui.type.${id}.chip`), onclick: () => (id === type ? undefined : onType(id)) }));
    const group = el("div", { class: "segmented", role: "radiogroup", "aria-labelledby": "pick-kind" }, ...buttons);
    group.addEventListener("keydown", (event) => {
      const next = typeAfterKey(ids, event.target.dataset.type ?? type, event.key);
      if (next !== null) {
        event.preventDefault();
        if (next !== type) {
          onType(next);
        }
      }
    });
    stepKind.replaceChildren(heading(numbers.type, "ui.models.step.type", "pick-kind"), group);
  }

  /**
   * Draw one row of the family step.
   * @param {Object} item - the family.
   * @returns {HTMLElement} the row.
   */
  function familyRow(item) {
    const reason = familyReason(item, state, kind, gpu, true);
    const input = el("input", { type: "radio", name: "pick-family", id: `pick-family-${item.id}`, value: item.id, disabled: reason !== null, "aria-labelledby": `pick-family-${item.id}-name`, "aria-describedby": `pick-family-${item.id}-text` });
    input.checked = family?.id === item.id;
    input.addEventListener("change", () => choose(item.id, true));
    return el("label", { class: "pick-row", for: input.id }, input, familyBody(item, reason));
  }

  /**
   * Draw what a family card says: its name, at most two badges, one line about how it learns, one muted line of facts and
   * the reason it cannot be chosen; the long description, the sizes, the cost and the advice are behind "Details".
   * @param {Object} item - the family.
   * @param {string|null} reason - why it cannot be chosen, or null.
   * @returns {HTMLElement} the body of the row.
   */
  function familyBody(item, reason) {
    const advised = item.id === state?.advice?.family && state.advice.recommended === true;
    const details = el("details", { class: "pick-details" }, el("summary", { text: t("ui.models.picker.details") }), el("p", { class: "muted", text: localized(item.summary) }), el("p", { class: "muted", text: networkFacts(item) }), el("p", { class: "muted", text: t("ui.models.picker.cost_unmeasured") }), adviceLine(item, state));
    return el("span", { class: "pick-body", id: `pick-family-${item.id}-text` }, el("span", { class: "pick-name", id: `pick-family-${item.id}-name`, text: localized(item.name) }), familyChips(item, kind, advised), el("span", { class: "muted pick-text", text: t(LINE_TEXT[item.approach] ?? LINE_TEXT.memory) }), el("span", { class: "muted pick-meta", text: familyMeta(item) }), item.licence?.research_only && !reason ? el("span", { class: "pick-note", text: t("ui.models.picker.research_note") }) : null, reason ? el("span", { class: "pick-reason", text: reason }) : null, details);
  }

  /**
   * Give why a network cannot be chosen now, or null (the reason of the rows).
   * @param {Object} item - the network.
   * @returns {string|null} the sentence.
   */
  function reasonOf(item) {
    return familyReason(item, state, kind, gpu, true);
  }

  /**
   * Draw the family step of the grouped mode: one radio card per group of networks, the recommended one first and
   * marked, Domain last after a divider; a card with nothing usable stays selectable so its reasons can be read.
   */
  function drawGroups() {
    if (!grouped) {
      return;
    }
    const groups = groupNetworks(list, reasonOf);
    const recommended = recommendedNetwork(list, reasonOf, kind);
    const cards = groups.map((item, index) => {
      const on = item.id === group;
      const count = t("ui.models.picker.networks", { count: item.networks.length, n: item.networks.length });
      const usable = item.usable === 0 ? t("ui.models.picker.none_usable_here") : item.usable < item.networks.length ? t("ui.models.picker.usable_here", { n: item.usable }) : "";
      const card = el("button", { type: "button", role: "radio", class: `group-card${item.id === "domain" ? " group-card-domain" : ""}`, "data-group": item.id, "aria-checked": String(on), tabindex: on ? "0" : "-1", onclick: () => chooseGroup(item.id) }, on ? el("span", { class: "group-check", "aria-hidden": "true" }, icon("check")) : null, el("span", { class: "group-name", text: t(`ui.models.group.${item.id}.name`) }), recommended && groupOf(recommended) === item.id ? el("span", { class: "badge badge-brand", text: t("ui.models.picker.recommended_network") }) : null, el("span", { class: "group-when", text: t(`ui.models.group.${item.id}.when`) }), el("span", { class: "group-count", text: [count, usable].filter(Boolean).join(" · ") }));
      card.addEventListener("keydown", (event) => {
        const target = radioMove(groups.length, index, event.key);
        if (target !== null) {
          event.preventDefault();
          chooseGroup(groups[target].id);
          stepGroup.querySelector(`[data-group="${groups[target].id}"]`)?.focus();
        }
      });
      return card;
    });
    stepGroup.replaceChildren(heading(numbers.group, "ui.models.step.family", "pick-group"), el("div", { class: "group-cards", role: "radiogroup", "aria-labelledby": "pick-group" }, ...cards));
  }

  /**
   * Choose a group: its recommended network, else its first usable one, else its first.
   * @param {string} id - the group.
   */
  function chooseGroup(id) {
    group = id;
    way = "all";
    const members = list.filter((item) => groupOf(item) === id);
    const pick = recommendedNetwork(members, reasonOf, kind) ?? members[0] ?? null;
    choose(pick?.id ?? null, true);
  }

  /**
   * Draw the filter of the ways of learning, only when the group has networks of both ways.
   * @param {Array<Object>} members - the networks of the group.
   * @returns {HTMLElement|null} the filter.
   */
  function wayFilter(members) {
    const fine = members.filter((item) => item.approach === FINETUNE).length;
    if (fine === 0 || fine === members.length) {
      return null;
    }
    const counts = { all: members.length, memory: members.length - fine, finetune: fine };
    return el("div", { class: "segmented way-filter", role: "group", "aria-label": t("ui.models.picker.way") }, ...WAYS.map((item) => el("button", { type: "button", "aria-pressed": String(way === item), text: t(`ui.models.picker.way_${item}`, { n: counts[item] }), onclick: () => {
      way = item;
      drawFamilies();
    } })));
  }

  /**
   * Draw the network step: one radio row per network (of the chosen family in the grouped mode, through the filter
   * of the ways of learning), or, when the functionality has only one network and it can be used, a line that
   * names it.
   */
  function drawFamilies() {
    drawGroups();
    stepFamily.replaceChildren(heading(numbers.family, "ui.models.step.network", "pick-family"));
    if (grouped) {
      const members = list.filter((item) => groupOf(item) === group);
      const filter = wayFilter(members);
      const shown = networksOfWay(members, filter ? way : "all");
      if (filter) {
        stepFamily.append(filter);
      }
      if (shown.length === 0) {
        stepFamily.append(el("p", { class: "muted", text: t("ui.models.picker.no_way") }));
        return;
      }
      stepFamily.append(el("div", { class: "pick-list", role: "radiogroup", "aria-labelledby": "pick-family" }, ...orderNetworks(shown, reasonOf, kind).map(familyRow)));
      return;
    }
    if (list.length === 0) {
      stepFamily.append(el("p", { class: "muted", text: t("ui.models.picker.none") }));
      return;
    }
    const only = list.length === 1 ? list[0] : null;
    if (only && familyReason(only, state, kind, gpu, true) === null) {
      stepFamily.append(el("div", { class: "pick-only" }, el("p", { class: "pick-only-line", text: t("ui.models.picker.only_one", { name: localized(only.name), functionality: t(`ui.type.${type}.chip`) }) }), familyBody(only, null)));
      return;
    }
    const rows = orderNetworks(list, (item) => familyReason(item, state, kind, gpu, true), kind);
    stepFamily.append(el("div", { class: "pick-list", role: "radiogroup", "aria-labelledby": "pick-family" }, ...rows.map(familyRow)));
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
    const parts = [[t(`ui.type.${type}.chip`), numbers.type === null ? null : stepKind], [grouped && group ? t(`ui.models.group.${group}.name`) : null, stepGroup], [family ? localized(family.name) : null, stepFamily], [variantLabel, stepSize]].filter(([text]) => Boolean(text));
    const items = parts.flatMap(([text, step], index) => [index > 0 ? el("span", { class: "picker-sep", "aria-hidden": "true", text: "›" }) : null, step ? el("button", { type: "button", class: "btn btn-link picker-crumb", text, onclick: () => focusStep(step) }) : el("span", { text })]).filter(Boolean);
    summary.replaceChildren(...items);
    said.textContent = parts.slice(1).map(([text]) => text).join(", ");
    if (placing) {
      onPlace({ group: grouped ? group : null, network: family?.id ?? null, size: variant || null });
    }
  }

  /**
   * Scroll to a step and move the focus to its heading.
   * @param {HTMLElement} step - the step.
   */
  function focusStep(step) {
    const title = step.querySelector(".picker-heading");
    if (title) {
      title.tabIndex = -1;
      title.focus({ preventScroll: true });
      title.scrollIntoView({ block: "nearest" });
    }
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
    if (family) {
      group = groupOf(family);
    }
    if (defaults && family) {
      variant = defaultsFor(family, kind).variant;
    }
    drawFamilies();
    stepSize.replaceChildren(heading(numbers.size, "ui.models.step.size", "pick-size"), family ? el("div", { class: "pick-list", role: "radiogroup", "aria-labelledby": "pick-size" }, ...family.variants.map(sizeRow)) : el("p", { class: "muted", text: t("ui.models.picker.pick_family") }));
    if (keepForm && form && family) {
      form.reset(defaultsFor(family, kind).params);
    } else {
      form = family ? createParamForm({ schema: family.params, defaults: defaultsFor(family, kind).params, idPrefix: `param-${family.id}`, onChange }) : null;
    }
    stepParams.replaceChildren(heading(numbers.params, "ui.models.step.params", "pick-params"), form ? form.element : el("p", { class: "muted", text: t("ui.models.picker.pick_family") }));
    drawSummary();
    if (notify) {
      onChange();
    }
  }

  drawKind();
  choose(family?.id ?? null, true, false, false);
  if (family && asked.size && family.id === asked.network) {
    variant = asked.size;
    choose(family.id, false, false, false);
  }
  placing = true;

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
      const keep = family && familyReason(family, state, kind, gpu, true) === null ? family : recommendedNetwork(list, (item) => familyReason(item, state, kind, gpu, true), kind);
      choose(keep?.id ?? family?.id ?? null, true, keep?.id === family?.id);
    },
  };
}
