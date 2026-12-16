/**
 * The model picker: which family, which size and which parameters (the same three steps for every annotation type),
 * with the summary of the choice on top and a "Reset" that goes back to the defaults. The annotation type is not a
 * step: it is the one of the top bar (and of the page-level switch on a phone). A
 * family that cannot be chosen is shown disabled with the reason written beside it (not installed, licence, not
 * enough examples). A family that runs only on a GPU says so with a tag and stays choosable.
 * @module components/model-picker
 */

import { el } from "../shell/dom.js";
import { FINETUNE, changedParams, defaultsFor, groupNetworks, groupOf, licenceChips, licenceParts, localized, offered, orderNetworks, readChoice, recommendedNetwork, shouldGroup, unavailableReason } from "../shell/families.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { BOX_TYPES, SHAPE_TYPES } from "../shell/types.js";
import { showToast } from "../shell/toast.js";
import { createInstallBox, createRemoveMenu } from "./install-extra.js";
import { createParamForm } from "./param-form.js";
import { VERDICT_TEXT } from "./verdict-text.js";

const REASON_TEXT = {
  needs_extra: "ui.models.reason.needs_extra",
  licence: "ui.models.reason.licence",
  few_examples: "ui.models.reason.few_examples",
  few_boxes: "ui.models.reason.few_boxes",
  no_detection: "ui.models.reason.no_detection",
  not_verified: "ui.models.reason.not_verified",
  derived_no_version: "ui.models.reason.derived_no_version",
  derived_no_common_class: "ui.models.reason.derived_no_common_class",
};
const LINE_TEXT = { memory: "ui.models.picker.line.memory", finetune: "ui.models.picker.line.finetune", matching: "ui.models.picker.line.matching", derived: "ui.models.picker.line.derived", pool: "ui.models.picker.line.pool" };
// a family by example or derived that answers with masks (regions or objects), not boxes
const MASK_LINE_TEXT = { matching: "ui.models.picker.line.matching_masks", derived: "ui.models.picker.line.derived_masks" };
/**
 * Choose the one-line description of a family: by its approach, except that a family that is trained per project
 * without being a fine-tuning one (it has a number of training `steps`, as EfficientAD) says that it trains, one that
 * compares the images with each other (`closest_share`, as MuSc) says so, and one by example or derived says whether it
 * works with boxes or with masks (what it `produces`).
 * @param {Object} family - a family of the catalogue.
 * @returns {string} the text key.
 */
export function lineOf(family) {
  if (family.params?.properties?.closest_share) {  // scores each image against the others of the set, as MuSc does
    return LINE_TEXT.pool;
  }
  if (family.params?.properties?.steps) {
    return LINE_TEXT.finetune;
  }
  const boxes = (family.produces ?? ["boxes"]).includes("boxes");
  return (boxes ? null : MASK_LINE_TEXT[family.approach]) ?? LINE_TEXT[family.approach] ?? LINE_TEXT.memory;
}
const WARNED = new Set(["gated", "research_only", "not_verified"]);
const MATURITY_TEXT = { proven: "ui.models.maturity.proven", practical: "ui.models.maturity.practical", experimental: "ui.models.maturity.experimental" };
const APPROACH_ORDER = { memory: 0, finetune: 1 };

/**
 * Say why a family cannot be used now, or null.
 * @param {Object} family - a family of the catalogue.
 * @param {Object|null} state - the learn state of the type.
 * @param {boolean} [readOnly] - leave out "too few examples": the family can be read and chosen (the choice is
 *   harmless) and the Learn card says the requirement once, so no card repeats it.
 * @returns {string|null} the sentence, or null when it can be used.
 */
export function familyReason(family, state, readOnly = false) {
  const unavailable = unavailableReason(family, state);
  const found = readOnly && /^few_/.test(unavailable?.key ?? "") ? null : unavailable;
  return found === null ? null : t(REASON_TEXT[found.key], found.params);
}

/**
 * Say, on the row of the family the rule names, whether fine-tuning is recommended now (about 50 examples in
 * every class and "No clear difference" between the last two memory versions) and how far the type is from it.
 * @param {Object} item - a family of the catalogue.
 * @param {Object|null} state - the learn state of the type (`advice` from `GET .../models`).
 * @returns {HTMLElement|null} the line, or null for the other families.
 */
function adviceLine(item, state) {
  const advice = state?.advice;
  if (!advice || advice.family !== item.id) {
    return null;
  }
  if (advice.recommended) {
    return el("span", { class: "pick-meta" }, el("span", { class: "badge badge-brand", text: t("ui.models.picker.recommended") }), " ", el("span", { text: t("ui.models.advice.met", { per_class: advice.examples_per_class }) }));
  }
  const sentence = t(VERDICT_TEXT[advice.verdict] ?? VERDICT_TEXT.not_compared, { a: t("ui.models.verdict.older"), b: t("ui.models.verdict.newer") });
  const verdict = sentence.charAt(0).toLowerCase() + sentence.slice(1);
  const rule = t("ui.models.advice.rule", { per_class: advice.examples_per_class, smallest: advice.smallest_class });
  // the rule already names the wanted verdict: the line says the current one only when it is another
  const now = advice.verdict === "no_clear_difference" ? "" : ` ${t("ui.models.advice.now", { verdict })}`;
  return el("span", { class: "muted pick-meta", text: rule + now });
}

/**
 * Order the families: a family that derives boxes from a region model the project has comes first, then the ones that
 * learn at once, then the fine-tuning ones, each by name.
 * @param {Array<Object>} families - the families of one functionality.
 * @param {Object|null} [state] - the learn state of the type (`derived`).
 * @returns {Array<Object>} a sorted copy.
 */
export function sortFamilies(families, state = null) {
  const rank = (family) => (family.approach === "derived" && state?.derived?.available ? -1 : (APPROACH_ORDER[family.approach] ?? 9));
  return [...families].sort((a, b) => rank(a) - rank(b) || a.id.localeCompare(b.id));
}

/**
 * Number the steps of the picker: Family, Size and Parameters, the same for every annotation type (the groups of
 * networks are a filter row inside the family step, not a step of their own).
 * @returns {{family: number, size: number, params: number}} the number of each step.
 */
export function stepNumbers() {
  return { family: 1, size: 2, params: 3 };
}

/** The ways of learning the network filter offers, in order. */
const WAYS = ["all", "memory", "finetune"];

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
 * Split the label of a size that names two networks ("SAM 2.1 Hiera-T + DINOv2 ViT-S/14") into the part that changes
 * from size to size (its last word, "Hiera-T") and the partner it comes with.
 * @param {string} label - the label of the variant.
 * @returns {{title: string, partner: string}} the title of the card and the partner ("" when the label has one network).
 */
export function splitSize(label) {
  const at = label.indexOf(" + ");
  if (at < 0) {
    return { title: label, partner: "" };
  }
  const left = label.slice(0, at);
  return { title: left.split(" ").pop() ?? left, partner: label.slice(at + 3) };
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
 * Make the badges of a family card: at most two, "Recommended" (soft brand colour, with a check) and, for a family that
 * runs only on a GPU, the neutral tag "Requires a GPU" (green and amber are kept for ok and warning, not for a property).
 * @param {Object} family - a family of the catalogue.
 * @param {string} kind - the kind of device the recommendation is read for.
 * @param {boolean} [advised] - the rule of the advice recommends this family now.
 * @returns {HTMLElement} the badges (an empty span when there is none).
 */
function familyChips(family, kind, advised = false) {
  const recommended = advised || (family.recommended_for ?? []).includes(kind);
  return el(
    "span",
    { class: "picker-badges" },
    recommended ? el("span", { class: "badge badge-brand" }, icon("check"), el("span", { text: t("ui.models.picker.recommended") })) : null,
    family.devices?.cpu === "no" ? el("span", { class: "badge", text: t("ui.models.picker.requires_gpu") }) : null,
  );
}

/**
 * Write the one muted line of a family card: the range of sizes, the licence (with its warning, when it has one) and
 * how mature the family is.
 * @param {Object} family - a family of the catalogue.
 * @returns {string} for example "22 to 86 M parameters · Apache-2.0 · Proven".
 */
function familyMeta(family) {
  const warnings = licenceChips(family).filter((chip) => WARNED.has(chip.key)).map((chip) => t(`ui.models.licence.${chip.key}`, chip.params));
  return [sizeRange(family), ...licenceText(family), ...warnings, t(MATURITY_TEXT[family.maturity] ?? "ui.models.maturity.practical")].filter(Boolean).join(" · ");
}

/**
 * Write the licence of a family: the code licence, then the weights licence when it differs.
 * @param {Object} family - a family of the catalogue.
 * @returns {Array<string>} for example ["Apache-2.0", "weights dinov3-license"] (empty strings are left out by the caller).
 */
function licenceText(family) {
  const { code, weights } = licenceParts(family);
  return [code, weights ? t("ui.models.licence.weights", { weights }) : ""];
}

/**
 * Write the facts line of a network: the range of its sizes in millions of parameters, their names and its licence.
 * @param {Object} family - a network (a family of the catalogue).
 * @returns {string} for example "22 to 86 M parameters · ViT-S/14, ViT-B/14 · Apache-2.0".
 */
export function networkFacts(family) {
  const range = sizeRange(family);
  const names = (family.variants ?? []).map((variant) => variant.label).filter(Boolean).join(", ");
  return [range, names, ...licenceText(family)].filter(Boolean).join(" · ");
}

/**
 * Tell if a network is preferred: a derived one when the project can derive a model.
 * @param {Object} s - the state of the picker.
 * @param {Object} item - the network.
 * @returns {boolean} true when it is preferred.
 */
function prefer(s, item) {
  return item.approach === "derived" && s.state?.derived?.available === true;
}

/**
 * Give why a network cannot be chosen now, or null (the reason of the rows).
 * @param {Object} s - the state of the picker.
 * @param {Object} item - the network.
 * @returns {string|null} the sentence.
 */
function reasonOf(s, item) {
  return familyReason(item, s.state, true);
}

/**
 * Give the network recommended among some networks for the kind of device.
 * @param {Object} s - the state of the picker.
 * @param {Array<Object>} members - the networks.
 * @returns {Object|null} the network.
 */
function recommendedOf(s, members) {
  return recommendedNetwork(members, (item) => reasonOf(s, item), s.kind, (item) => prefer(s, item));
}

/**
 * Build the state of the picker: the options, the choice, and the elements.
 * @param {Object} options - how it works (see `createModelPicker`).
 * @returns {Object} the state.
 */
function createState(options) {
  const list = sortFamilies(offered(options.families, options.type), options.state);
  // The families of boxes and shapes differ by approach, licence and device, not by the backbone groups of the
  // classifiers: they are one list, all shown.
  const objects = BOX_TYPES.has(options.type) || SHAPE_TYPES.has(options.type);
  const s = { ...options, list, kind: options.kind, way: "all", placing: false, form: null, numbers: stepNumbers(), grouped: !objects && shouldGroup(list) };
  s.asked = readChoice(options.query, list);
  const wanted = list.find((item) => item.id === s.asked.network && reasonOf(s, item) === null) ?? null;
  s.family = wanted ?? recommendedOf(s, list);
  s.group = s.family ? groupOf(s.family) : (list[0] ? groupOf(list[0]) : null);
  s.variant = s.family ? defaultsFor(s.family, s.kind).variant : "";
  s.summary = el("p", { class: "picker-summary" });
  s.said = el("span", { class: "sr-only", "aria-live": "polite" });
  s.reset = el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.models.picker.reset"), title: t("ui.models.picker.reset_help"), hidden: true, onclick: () => resetChoice(s) });
  s.stepFamily = el("div", { class: "picker-step" });
  s.stepSize = el("div", { class: "picker-step" });
  s.stepParams = el("div", { class: "picker-step" });
  s.element = el("div", { class: "picker" }, el("div", { class: "picker-top" }, s.summary, s.said, s.reset), s.stepFamily, s.stepSize, s.stepParams);
  return s;
}

/**
 * Make a numbered heading of a step.
 * @param {number} number - the step number.
 * @param {string} key - the text key of its title.
 * @param {string} id - the id of the heading.
 * @returns {HTMLElement} the heading.
 */
function heading(number, key, id) {
  return el("h2", { class: "picker-heading", id }, el("span", { class: "picker-number", "aria-hidden": "true", text: String(number) }), el("span", { text: t(key) }));
}

/**
 * Draw one row of the family step.
 * @param {Object} s - the state of the picker.
 * @param {Object} item - the family.
 * @returns {HTMLElement} the row.
 */
function familyRow(s, item) {
  const reason = reasonOf(s, item);
  const input = el("input", { type: "radio", name: "pick-family", id: `pick-family-${item.id}`, value: item.id, disabled: reason !== null, "aria-labelledby": `pick-family-${item.id}-name`, "aria-describedby": `pick-family-${item.id}-text` });
  input.checked = s.family?.id === item.id;
  input.addEventListener("change", () => choose(s, item.id, true));
  return el("label", { class: "pick-row", for: input.id }, input, familyBody(s, item, reason));
}

/**
 * Draw the name of a family card; an installed family whose extra can be removed has its "more" menu next to it.
 * @param {Object} s - the state of the picker.
 * @param {Object} item - the family.
 * @returns {HTMLElement} the name, or the name and the menu.
 */
function familyName(s, item) {
  const name = el("span", { class: "pick-name", id: `pick-family-${item.id}-name`, text: localized(item.name) });
  return item.can_remove ? el("span", { class: "pick-head" }, name, createRemoveMenu({ family: item, families: s.families, onRemoved: s.onInstalled, signal: s.signal })) : name;
}

/**
 * Draw what a family card says: its name, at most two badges, one line about how it learns, one muted line of facts and
 * the reason it cannot be chosen; the long description, the sizes, the cost and the advice are behind "Details".
 * @param {Object} s - the state of the picker.
 * @param {Object} item - the family.
 * @param {string|null} reason - why it cannot be chosen, or null.
 * @returns {HTMLElement} the body of the row.
 */
function familyBody(s, item, reason) {
  const advised = (item.id === s.state?.advice?.family && s.state.advice.recommended === true) || prefer(s, item);
  const details = el("details", { class: "pick-details" }, el("summary", { text: t("ui.models.picker.details") }), el("p", { class: "muted", text: localized(item.summary) }), el("p", { class: "muted", text: networkFacts(item) }), adviceLine(item, s.state));
  return el("span", { class: "pick-body", id: `pick-family-${item.id}-text` }, familyName(s, item), familyChips(item, s.kind, advised), el("span", { class: "muted pick-text", text: t(lineOf(item)) }), el("span", { class: "muted pick-meta", text: familyMeta(item) }), item.licence?.research_only && !reason ? el("span", { class: "pick-note", text: t("ui.models.picker.research_note") }) : null, reason ? el("span", { class: "pick-reason", text: reason }) : null, item.status === "needs_extra" ? createInstallBox({ family: item, onInstalled: s.onInstalled, signal: s.signal }) : null, details);
}

/**
 * Move between the group chips with the arrow keys.
 * @param {Object} s - the state of the picker.
 * @param {Array<Object>} groups - the groups drawn.
 * @param {number} index - the chip the key was pressed on.
 * @param {KeyboardEvent} event - the key.
 */
function onGroupKey(s, groups, index, event) {
  const target = radioMove(groups.length, index, event.key);
  if (target !== null) {
    event.preventDefault();
    chooseGroup(s, groups[target].id);
    s.stepFamily.querySelector(`[data-group="${groups[target].id}"]`)?.focus();
  }
}

/**
 * Draw one chip of the group filter.
 * @param {Object} s - the state of the picker.
 * @param {Array<Object>} groups - the groups drawn.
 * @param {Object|null} recommended - the network recommended among all.
 * @param {Object} item - the group.
 * @param {number} index - its place.
 * @returns {HTMLElement} the chip.
 */
function groupChip(s, groups, recommended, item, index) {
  const on = item.id === s.group;
  const card = el("button", { type: "button", role: "radio", "data-group": item.id, "aria-checked": String(on), tabindex: on ? "0" : "-1", title: recommended && groupOf(recommended) === item.id ? t("ui.models.picker.recommended") : null, text: `${t(`ui.models.group.${item.id}.name`)} (${item.networks.length})`, onclick: () => chooseGroup(s, item.id) });
  card.addEventListener("keydown", (event) => onGroupKey(s, groups, index, event));
  return card;
}

/**
 * Draw the group filter of the family step in the grouped mode: one chip per group of networks (the recommended
 * one marked), Domain last; the sentence of the chosen group is under the row. A group with nothing usable stays
 * choosable so its reasons can be read.
 * @param {Object} s - the state of the picker.
 * @returns {HTMLElement|null} the filter and its sentence, or null when the networks are not grouped.
 */
function groupFilter(s) {
  if (!s.grouped) {
    return null;
  }
  const groups = groupNetworks(s.list, (item) => reasonOf(s, item));
  const recommended = recommendedOf(s, s.list);
  const buttons = groups.map((item, index) => groupChip(s, groups, recommended, item, index));
  return el("div", { class: "group-filter" }, el("div", { class: "segmented way-filter", role: "radiogroup", "aria-label": t("ui.models.picker.group") }, ...buttons), el("p", { class: "muted group-when", text: t(`ui.models.group.${s.group}.when`) }));
}

/**
 * Choose a group: its recommended network, else its first usable one, else its first.
 * @param {Object} s - the state of the picker.
 * @param {string} id - the group.
 */
function chooseGroup(s, id) {
  s.group = id;
  s.way = "all";
  const members = s.list.filter((item) => groupOf(item) === id);
  const pick = recommendedOf(s, members) ?? members[0] ?? null;
  choose(s, pick?.id ?? null, true);
}

/**
 * Give the family chosen after a way filter: the chosen one while the filter still shows it, else the recommended
 * one of those shown, else the first shown, so the page never runs a family the list no longer shows.
 * @param {Array<Object>} shown - the networks the filter shows.
 * @param {string|null} current - the family chosen before.
 * @param {Object|null} recommended - the network recommended among those shown.
 * @returns {string|null} the family to choose.
 */
export function familyAfterWay(shown, current, recommended) {
  if (current && shown.some((item) => item.id === current)) {
    return current;
  }
  return (recommended ?? shown[0])?.id ?? null;
}

/**
 * Show the networks of one way of learning; when the chosen family is not among them, choose one that is.
 * @param {Object} s - the state of the picker.
 * @param {string} item - the way ("all", "memory" or "finetune").
 */
function chooseWay(s, item) {
  s.way = item;
  const shown = networksOfWay(s.list.filter((network) => groupOf(network) === s.group), item);
  const id = familyAfterWay(shown, s.family?.id ?? null, recommendedOf(s, shown));
  if (id === (s.family?.id ?? null)) {
    drawFamilies(s);
    return;
  }
  choose(s, id, true);
}

/**
 * Draw the filter of the ways of learning, only when the group has networks of both ways.
 * @param {Object} s - the state of the picker.
 * @param {Array<Object>} members - the networks of the group.
 * @returns {HTMLElement|null} the filter.
 */
function wayFilter(s, members) {
  const fine = members.filter((item) => item.approach === FINETUNE).length;
  if (fine === 0 || fine === members.length) {
    return null;
  }
  const counts = { all: members.length, memory: members.length - fine, finetune: fine };
  return el("div", { class: "segmented way-filter", role: "group", "aria-label": t("ui.models.picker.way") }, ...WAYS.map((item) => el("button", { type: "button", "aria-pressed": String(s.way === item), title: t(`ui.models.picker.way_${item}_help`), text: t(`ui.models.picker.way_${item}`, { n: counts[item] }), onclick: () => chooseWay(s, item) })));
}

/**
 * Draw the family step in the grouped mode: the group filter, the filter of the ways and the rows of the group.
 * @param {Object} s - the state of the picker.
 */
function drawGrouped(s) {
  s.stepFamily.append(groupFilter(s));
  const members = s.list.filter((item) => groupOf(item) === s.group);
  const filter = wayFilter(s, members);
  const shown = networksOfWay(members, filter ? s.way : "all");
  if (filter) {
    s.stepFamily.append(filter);
  }
  if (shown.length === 0) {
    s.stepFamily.append(el("p", { class: "muted", text: t("ui.models.picker.no_way") }));
    return;
  }
  s.stepFamily.append(el("div", { class: "pick-list", role: "radiogroup", "aria-labelledby": "pick-family" }, ...orderNetworks(shown, (item) => reasonOf(s, item), s.kind).map((item) => familyRow(s, item))));
}

/**
 * Draw the family step: one radio row per family (of the chosen group in the grouped mode, through the filters of
 * the group and of the ways of learning), or, when the functionality has only one network and it can be used, a line that
 * names it.
 * @param {Object} s - the state of the picker.
 */
function drawFamilies(s) {
  s.stepFamily.replaceChildren(heading(s.numbers.family, "ui.models.step.family", "pick-family"));
  if (s.grouped) {
    drawGrouped(s);
    return;
  }
  if (s.list.length === 0) {
    s.stepFamily.append(el("p", { class: "muted", text: t("ui.models.picker.none") }));
    return;
  }
  const only = s.list.length === 1 ? s.list[0] : null;
  if (only && reasonOf(s, only) === null) {
    s.stepFamily.append(el("div", { class: "pick-only" }, el("p", { class: "pick-only-line", text: t("ui.models.picker.only_one", { name: localized(only.name), functionality: t(`ui.type.${s.type}.chip`) }) }), familyBody(s, only, null)));
    return;
  }
  const rows = orderNetworks(s.list, (item) => reasonOf(s, item), s.kind);
  s.stepFamily.append(el("div", { class: "pick-list", role: "radiogroup", "aria-labelledby": "pick-family" }, ...rows.map((item) => familyRow(s, item))));
}

/**
 * Choose a size of the family.
 * @param {Object} s - the state of the picker.
 * @param {string} id - the variant.
 */
function chooseSize(s, id) {
  s.variant = id;
  drawSummary(s);
  s.onChange();
}

/**
 * Draw one row of the size step.
 * @param {Object} s - the state of the picker.
 * @param {Object} item - the variant of the family.
 * @returns {HTMLElement} the row.
 */
function sizeRow(s, item) {
  const input = el("input", { type: "radio", name: "pick-size", id: `pick-size-${item.id}`, value: item.id, "aria-labelledby": `pick-size-${item.id}-name` });
  input.checked = s.variant === item.id;
  input.addEventListener("change", () => chooseSize(s, item.id));
  const recommended = defaultsFor(s.family, s.kind).variant === item.id;
  const { title, partner } = splitSize(item.label);
  const meta = partner ? t("ui.models.picker.size_with", { name: partner, millions: item.params_m }) : t("ui.models.picker.size_params", { millions: item.params_m });
  return el("label", { class: "pick-row pick-row-small", for: input.id }, input, el("span", { class: "pick-body" }, el("span", { class: "pick-title" }, el("span", { class: "pick-name", id: `pick-size-${item.id}-name`, text: title }), recommended ? el("span", { class: "badge badge-brand" }, icon("check"), el("span", { text: t("ui.models.picker.recommended") })) : null), el("span", { class: "muted pick-meta", text: meta })));
}

/**
 * Draw the summary line of the choice.
 * @param {Object} s - the state of the picker.
 */
function drawSummary(s) {
  const variantLabel = s.family?.variants.find((item) => item.id === s.variant)?.label;
  const all = [[t(`ui.type.${s.type}.chip`), null], [s.grouped && s.group ? t(`ui.models.group.${s.group}.name`) : null, null], [s.family ? localized(s.family.name) : null, s.stepFamily], [variantLabel, s.stepSize]].filter(([text]) => Boolean(text));
  const parts = all.slice(-2);
  s.summary.title = all.map(([text]) => text).join(" › ");
  const items = parts.flatMap(([text, step], index) => [index > 0 ? el("span", { class: "picker-sep", "aria-hidden": "true", text: "›" }) : null, step ? el("button", { type: "button", class: "btn btn-link picker-crumb", text, onclick: () => focusStep(step) }) : el("span", { class: "picker-crumb-text", text })]).filter(Boolean);
  s.summary.replaceChildren(...items);
  s.said.textContent = all.slice(1).map(([text]) => text).join(", ");
  if (s.placing) {
    s.onPlace({ group: s.grouped ? s.group : null, network: s.family?.id ?? null, size: s.variant || null });
  }
  drawReset(s);
}

/**
 * Tell whether the choice keeps the defaults of its family: the default size and no parameter changed.
 * @param {{variant: string, params: Object}} choice - what `choiceOf` gives.
 * @param {string} variant - the default size of the family on the device.
 * @returns {boolean} true when Reset to defaults would change nothing.
 */
export function atDefaults(choice, variant) {
  return choice.variant === variant && Object.keys(choice.params).length === 0;
}

/**
 * Show Reset to defaults only when the size or a parameter differs from the defaults of the family.
 * @param {Object} s - the state of the picker.
 */
function drawReset(s) {
  s.reset.hidden = !s.family || atDefaults(choiceOf(s), defaultsFor(s.family, s.kind).variant);
}

/**
 * Follow a change of a parameter: Reset to defaults may appear or go, then the caller is told.
 * @param {Object} s - the state of the picker.
 */
function formChanged(s) {
  drawReset(s);
  s.onChange();
}

/**
 * Bring back the default size and parameters of the family chosen and say so; the focus goes to the size chosen,
 * since the button hides once the defaults are back.
 * @param {Object} s - the state of the picker.
 */
function resetChoice(s) {
  choose(s, s.family?.id ?? null, true);
  const text = t("ui.models.picker.reset_done");
  s.said.textContent = text;
  showToast(text, { kind: "ok" });
  s.stepSize.querySelector("input:checked")?.focus();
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
 * Draw the size step of the family chosen.
 * @param {Object} s - the state of the picker.
 */
function drawSizes(s) {
  s.stepSize.replaceChildren(
    heading(s.numbers.size, "ui.models.step.size", "pick-size"),
    ...(s.family
      ? [el("p", { class: "muted", text: t("ui.models.picker.size_hint") }), el("div", { class: "pick-list", role: "radiogroup", "aria-labelledby": "pick-size" }, ...s.family.variants.map((item) => sizeRow(s, item)))]
      : [el("p", { class: "muted", text: t("ui.models.picker.pick_family") })]),
  );
}

/**
 * Choose a family (the first choice, a click, or Reset to defaults) and draw the steps that depend on it.
 * @param {Object} s - the state of the picker.
 * @param {string|null} id - the family id.
 * @param {boolean} defaults - take the defaults of the device (a new choice or Reset to defaults).
 * @param {boolean} [keepForm=false] - keep the form of the parameters (the device changed, not the family).
 * @param {boolean} [notify=true] - tell `onChange` (not at the first drawing, when the caller is still being built).
 */
function choose(s, id, defaults, keepForm = false, notify = true) {
  s.family = s.list.find((item) => item.id === id) ?? null;
  if (s.family) {
    s.group = groupOf(s.family);
  }
  if (defaults && s.family) {
    s.variant = defaultsFor(s.family, s.kind).variant;
  }
  drawFamilies(s);
  drawSizes(s);
  if (keepForm && s.form && s.family) {
    s.form.reset(defaultsFor(s.family, s.kind).params);
  } else {
    s.form = s.family ? createParamForm({ schema: s.family.params, defaults: defaultsFor(s.family, s.kind).params, idPrefix: `param-${s.family.id}`, onChange: () => formChanged(s) }) : null;
  }
  s.stepParams.replaceChildren(heading(s.numbers.params, "ui.models.step.params", "pick-params"), s.form ? s.form.element : el("p", { class: "muted", text: t("ui.models.picker.pick_family") }));
  drawSummary(s);
  if (notify) {
    s.onChange();
  }
}

/**
 * Give the choice: the family, the size, the parameters that differ from the defaults, and the defaults.
 * @param {Object} s - the state of the picker.
 * @returns {{family: string|null, variant: string, params: Object, defaults: Object}} the choice.
 */
function choiceOf(s) {
  const defaults = s.family ? defaultsFor(s.family, s.kind) : { variant: "", params: {} };
  return { family: s.family?.id ?? null, variant: s.variant, params: s.form ? changedParams(s.form.values(), defaults.params) : {}, defaults: defaults.params };
}

/**
 * Move the defaults to another kind of device, keeping the family when it can still be used.
 * @param {Object} s - the state of the picker.
 * @param {string} next - the kind of device.
 */
function setDevice(s, next) {
  if (next === s.kind) {
    return;
  }
  s.kind = next;
  const keep = s.family && reasonOf(s, s.family) === null ? s.family : recommendedOf(s, s.list);
  choose(s, keep?.id ?? s.family?.id ?? null, true, keep?.id === s.family?.id);
}

/**
 * Create the picker.
 * @param {Object} options - how it works.
 * @param {string} options.type - the annotation type worked on (its functionality is the one chosen).
 * @param {Array<Object>} options.families - the answer of `GET /api/families`.
 * @param {Object|null} options.state - the learn state of the type (examples per class).
 * @param {string} options.kind - the kind of device the defaults and the recommendation are read for ("cpu", "mps" or
 *   "cuda"); it is never named on screen.
 * @param {Function} options.onChange - called with no argument after the choice changed.
 * @param {Object<string, string>} [options.query] - the query of the address (`family`, `network`, `size`): the
 *   choice to start from when it can be used.
 * @param {Function} [options.onPlace] - called with `{group, network, size}` after every change, to keep the choice in
 *   the address.
 * @param {Function} [options.onInstalled] - called when the installation of a family that was not installed ended.
 * @param {AbortSignal} [options.signal] - stops following an installation when the page is left.
 * @returns {{element: HTMLElement, choice: Function, valid: Function, setDevice: Function, family: Function}} the
 *   picker; `choice()` gives `{family, variant, params, defaults}`; `valid()` checks the parameters; `setDevice(kind)`
 *   moves the defaults to another kind of device; `family()` is the family chosen (or null when none can be used).
 */
export function createModelPicker({ type, families, state, kind, onChange, query = {}, onPlace = () => undefined, onInstalled = () => undefined, signal }) {
  const s = createState({ type, families, state, kind, onChange, query, onPlace, onInstalled, signal });
  choose(s, s.family?.id ?? null, true, false, false);
  if (s.family && s.asked.size && s.family.id === s.asked.network) {
    s.variant = s.asked.size;
    choose(s, s.family.id, false, false, false);
  }
  s.placing = true;  // the address follows the choice once the person changes it, not at the first drawing
  return {
    element: s.element,
    family: () => s.family,
    choice: () => choiceOf(s),
    valid: () => s.form !== null && s.form.valid(),
    setDevice: (next) => setDevice(s, next),
  };
}
