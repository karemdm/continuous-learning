/**
 * What the model picker knows about the families of the catalogue (`GET /api/families`): which ones to offer, the
 * defaults of the chosen device, the parameters of the schema, whether the examples are enough, and the time a
 * training still needs. Everything here is a pure function (no page, no request), so it is tested alone.
 * @module shell/families
 */

import { currentLanguage } from "./i18n.js";

/** The functionalities the picker lists, in order (the ones with no family yet are shown disabled). */
export const FUNCTIONALITIES = ["classification", "detection", "instance_segmentation", "semantic_segmentation", "anomaly"];
/** The families that fine-tune a network (the others learn from the examples at once). */
export const FINETUNE = "finetune";
/** Families whose id starts with this are for tests only and are never offered. */
const TEST_PREFIX = "fake-";

/**
 * Pick the text of a `{pt, en}` pair in the language of the interface.
 * @param {Object<string, string>|undefined} pair - the texts of a manifest field.
 * @returns {string} the text, the English one when the language is missing, or "".
 */
export function localized(pair) {
  return pair?.[currentLanguage()] ?? pair?.en ?? "";
}

/**
 * Keep the families a person can choose.
 * @param {Array<Object>} families - the answer of `GET /api/families`.
 * @param {string} functionality - the functionality of the annotation type worked on.
 * @returns {Array<Object>} its families, without the test ones.
 */
export function offered(families, functionality) {
  return families.filter((family) => family.functionality === functionality && !family.id.startsWith(TEST_PREFIX));
}

/**
 * Tell whether learning exists yet for an annotation kind (a kind with no family cannot learn: the models route
 * answers 422, so the Learn and suggest button must not call it).
 * @param {Array<Object>} families - the answer of `GET /api/families`.
 * @param {string} functionality - the functionality of the annotation type, for example "detection".
 * @returns {boolean} true when at least one family of the kind can be offered.
 */
export function learnsKind(families, functionality) {
  return offered(families, functionality).length > 0;
}

/**
 * Tell which kind of device an id is.
 * @param {string} device - "auto", "cpu", "mps" or "cuda:0".
 * @param {string} auto - the id that "auto" stands for (`GET /api/devices`).
 * @returns {string} "cpu", "mps" or "cuda".
 */
export function deviceKind(device, auto) {
  const id = device === "auto" ? auto : device;
  return String(id).split(":")[0];
}

/**
 * Give the variant and the parameters a family starts with on a kind of device.
 * @param {Object} family - a family of the catalogue.
 * @param {string} kind - "cpu", "mps" or "cuda".
 * @returns {{variant: string, params: Object}} the defaults the server would use.
 */
export function defaultsFor(family, kind) {
  const found = family.defaults?.[kind] ?? family.defaults?.cpu ?? {};
  return { variant: found.variant ?? family.variants[0]?.id ?? "", params: { ...(found.params ?? {}) } };
}

/**
 * Split the parameters of a schema into the ones always shown and the advanced ones (folded).
 * @param {Object} schema - the `params` JSON-Schema subset of a family.
 * @returns {{basic: Array<[string, Object]>, advanced: Array<[string, Object]>}} `[name, spec]` pairs in the order
 *   of the manifest.
 */
export function splitParams(schema) {
  const entries = Object.entries(schema?.properties ?? {});
  return { basic: entries.filter(([, spec]) => !spec["x-advanced"]), advanced: entries.filter(([, spec]) => spec["x-advanced"]) };
}

/**
 * Check one value against the spec of its parameter.
 * @param {Object} spec - the spec (`type`, `minimum`, `maximum`, `enum`).
 * @param {*} value - what the person typed or chose (a number, a string or a boolean).
 * @returns {{code: string, params: Object}|null} the problem (`required`, `whole`, `min`, `max`, `choice`) or null.
 */
export function paramProblem(spec, value) {
  if (spec.type === "boolean") {
    return null;
  }
  if (spec.enum) {
    return spec.enum.map(String).includes(String(value)) ? null : { code: "choice", params: {} };
  }
  if (value === "" || value === null || value === undefined || Number.isNaN(Number(value))) {
    return { code: "required", params: {} };
  }
  const number = Number(value);
  if (spec.type === "integer" && !Number.isInteger(number)) {
    return { code: "whole", params: {} };
  }
  if (spec.minimum !== undefined && number < spec.minimum) {
    return { code: "min", params: { min: spec.minimum } };
  }
  if (spec.maximum !== undefined && number > spec.maximum) {
    return { code: "max", params: { max: spec.maximum } };
  }
  return null;
}

/**
 * Turn what a form holds into typed values.
 * @param {Object} spec - the spec of the parameter.
 * @param {*} value - the raw value of the control.
 * @returns {*} a number for `integer` and `number` (and for a numeric enum), a boolean, or the text.
 */
export function typedValue(spec, value) {
  if (spec.type === "boolean") {
    return Boolean(value);
  }
  if (spec.type === "integer" || spec.type === "number") {
    return Number(value);
  }
  return value;
}

/**
 * Build the `params` of a request: only what differs from the defaults of the device, so a parameter the person
 * did not touch keeps following the device.
 * @param {Object} values - the typed values by name.
 * @param {Object} defaults - the defaults of the device.
 * @returns {Object} the changed values.
 */
export function changedParams(values, defaults) {
  return Object.fromEntries(Object.entries(values).filter(([name, value]) => value !== defaults[name]));
}

/**
 * Count the classes that have at least some examples.
 * @param {Object<string, number>} perClass - examples by class id (`state.per_class`).
 * @param {number} minimum - examples a class needs.
 * @returns {number} how many classes have that many.
 */
export function classesWith(perClass, minimum) {
  return Object.values(perClass ?? {}).filter((count) => count >= minimum).length;
}

/**
 * Say why a family cannot be chosen now.
 * @param {Object} family - a family of the catalogue.
 * @param {Object|null} state - the learn state of the type (`per_class`), or null while it is not read.
 * @returns {{key: string, params: Object}|null} a text key of `ui.models.reason.*` with its values, or null when
 *   the family can be used (the first problem wins: installation, device, licence, then the examples).
 */
export function unavailableReason(family, state) {
  if (family.status === "needs_extra") {
    return { key: "needs_extra", params: { extra: family.extra, missing: family.missing.join(", ") } };
  }
  if (family.status === "not_available") {
    return { key: "no_device", params: {} };
  }
  if (family.status === "licence_gate") {
    return { key: "licence", params: { licence: family.licence?.code ?? "" } };
  }
  const needed = family.needs?.min_per_class ?? 1;
  if (state && classesWith(state.per_class, needed) < 2) {
    return { key: "few_examples", params: { per_class: needed, ready: classesWith(state.per_class, needed) } };
  }
  return null;
}

/**
 * Estimate how long a training still needs, from the epochs already done.
 * @param {Object} run - a run of `GET .../runs` (`started`, `history`, `params`, `epochs`).
 * @param {number} now - the current time in milliseconds.
 * @returns {number|null} seconds left at most (early stopping can end sooner), or null before the first epoch.
 */
export function secondsLeft(run, now) {
  const done = run.history?.length ?? 0;
  const total = Number(run.epochs ?? run.params?.epochs ?? 0);
  const started = Date.parse(run.started);
  if (done === 0 || total <= done || Number.isNaN(started)) {
    return null;
  }
  const perEpoch = (now - started) / 1000 / done;
  return Math.max(0, perEpoch * (total - done));
}

/**
 * Find the epoch with the best validation macro-F1.
 * @param {Array<Object>} history - the epochs (`epoch`, `val_macro_f1`).
 * @returns {number|null} the epoch number, or null for an empty history.
 */
export function bestEpoch(history) {
  let best = null;
  for (const row of history ?? []) {
    if (best === null || row.val_macro_f1 > best.val_macro_f1) {
      best = row;
    }
  }
  return best === null ? null : best.epoch;
}
