/**
 * A family card of the model picker: its name, its badges, the line about how it learns, the muted line of facts, the
 * reason it cannot be chosen and the details; with the words of those lines and the order of the families.
 * @module components/family-card
 */

import { el } from "../shell/dom.js";
import { licenceChips, licenceParts, localized, unavailableReason } from "../shell/families.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { createInstallBox, createRemoveButton } from "./install-extra.js";
import { VERDICT_TEXT } from "./verdict-text.js";

const REASON_TEXT = {
  needs_extra: "ui.models.reason.needs_extra",
  licence: "ui.models.reason.licence",
  few_examples: "ui.models.reason.few_examples",
  few_classes: "ui.models.reason.few_classes",
  no_classes: "ui.models.reason.no_classes",
  few_boxes: "ui.models.reason.few_boxes",
  no_detection: "ui.models.reason.no_detection",
  not_verified: "ui.models.reason.not_verified",
  derived_no_version: "ui.models.reason.derived_no_version",
  derived_no_common_class: "ui.models.reason.derived_no_common_class",
};

const LINE_TEXT = { memory: "ui.models.picker.line.memory", finetune: "ui.models.picker.line.finetune", trains: "ui.models.picker.line.trains", matching: "ui.models.picker.line.matching", derived: "ui.models.picker.line.derived", pool: "ui.models.picker.line.pool" };

const MASK_KINDS = ["region_probs", "instance_masks"];

// a family by example, memory or derived that answers with masks (regions or objects), not boxes
const MASK_LINE_TEXT = { memory: "ui.models.picker.line.matching_masks", matching: "ui.models.picker.line.matching_masks", derived: "ui.models.picker.line.derived_masks" };

/**
 * Choose the one-line description of a family: by its approach, except that a family that trains a small network on
 * a frozen image model (it has a number of training `steps`, as EfficientAD and Dinomaly) says so, one that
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
    return LINE_TEXT.trains;
  }
  const masks = (family.produces ?? []).some((kind) => MASK_KINDS.includes(kind));
  return (masks ? MASK_LINE_TEXT[family.approach] : null) ?? LINE_TEXT[family.approach] ?? LINE_TEXT.memory;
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
export function prefer(s, item) {
  return item.approach === "derived" && s.state?.derived?.available === true;
}

/**
 * Draw the name of a family card; an installed family whose extra can be removed has its Remove button next to it.
 * @param {Object} s - the state of the picker.
 * @param {Object} item - the family.
 * @returns {HTMLElement} the name, or the name and the Remove button.
 */
function familyName(s, item) {
  const name = el("span", { class: "pick-name", id: `pick-family-${item.id}-name`, text: localized(item.name) });
  return item.can_remove ? el("span", { class: "pick-head" }, name, createRemoveButton({ family: item, families: s.families, onRemoved: s.onInstalled, signal: s.signal })) : name;
}

/**
 * Draw what a family card says: its name, at most two badges, one line about how it learns, one muted line of facts and
 * the reason it cannot be chosen; the long description, the sizes, the cost and the advice are behind "Details".
 * @param {Object} s - the state of the picker.
 * @param {Object} item - the family.
 * @param {string|null} reason - why it cannot be chosen, or null.
 * @returns {HTMLElement} the body of the row.
 */
export function familyBody(s, item, reason) {
  const advised = (item.id === s.state?.advice?.family && s.state.advice.recommended === true) || prefer(s, item);
  const details = el("details", { class: "pick-details" }, el("summary", { text: t("ui.models.picker.details") }), el("p", { class: "muted", text: localized(item.summary) }), el("p", { class: "muted", text: networkFacts(item) }), adviceLine(item, s.state));
  return el("span", { class: "pick-body", id: `pick-family-${item.id}-text` }, familyName(s, item), familyChips(item, s.kind, advised), el("span", { class: "muted pick-text", text: t(lineOf(item)) }), el("span", { class: "muted pick-meta", text: familyMeta(item) }), item.licence?.research_only && !reason ? el("span", { class: "pick-note", text: t("ui.models.picker.research_note") }) : null, reason ? el("span", { class: "pick-reason", text: reason }) : null, item.status === "needs_extra" ? createInstallBox({ family: item, onInstalled: s.onInstalled, signal: s.signal }) : null, details);
}
