/**
 * What the model picker knows about the families of the catalogue (`GET /api/families`): which ones to offer, the
 * defaults of the chosen device, the parameters of the schema, whether the examples are enough, and the time a
 * training still needs. Everything here is a pure function (no page, no request), so it is tested alone.
 * @module shell/families
 */

import { formatList, formatNumber } from "./format.js";
import { currentLanguage, hasText, t } from "./i18n.js";
import { ANOMALY, DETECTION } from "./types.js";

/** The families that fine-tune a network (the others learn from the examples at once). */
export const FINETUNE = "finetune";

/**
 * Tell whether a family learns through a training job (the Train button and the run card): every fine-tuning family,
 * and any family whose `fit` runs in a worker (a detection family that matches by example, for instance). A memory
 * family of classification learns at once in the server instead, and so does the anomaly type: its
 * bank is built by the learning job (`POST .../learn`), never by `POST .../train` (that route answers 422).
 * @param {Object|null} family - a family of the catalogue.
 * @returns {boolean} true when learning is a training job.
 */
export function runsAsTraining(family) {
  if (family?.functionality === ANOMALY) {
    return false;
  }
  return family?.approach === FINETUNE || family?.operations?.fit?.where === "worker";
}
/** Families whose id starts with this are for tests only: offered only when the server runs in test mode. */
const TEST_PREFIX = "fake-";
/** What one example of the learn state is for a type of boxes (`state.unit`). */
export const BOXES_UNIT = "boxes";
/** What one example of the learn state is for a type of polygons and masks (`state.unit`). */
export const OBJECTS_UNIT = "objects";

/**
 * Pick the text of a `{pt, en}` pair in the language of the interface.
 * @param {Object<string, string>|undefined} pair - the texts of a manifest field.
 * @returns {string} the text, the English one when the language is missing, or "".
 */
export function localized(pair) {
  return pair?.[currentLanguage()] ?? pair?.en ?? "";
}

/**
 * Give the text of one value of a choice list: the manifest's `x-enum-labels` in the language of the interface,
 * or "Set by the model" for `auto`, or the value itself when it has none (a fraction is written as the language
 * writes it).
 * @param {Object} spec - the spec of the parameter.
 * @param {*} option - one of its `enum` values.
 * @returns {string} for example "4: the 4 rotations", "4", or "0,3" in pt.
 */
export function optionLabel(spec, option) {
  const named = localized(spec?.["x-enum-labels"]?.[String(option)]);
  if (named) {
    return named;
  }
  if (option === "auto" || option === null) {
    return t("ui.models.param.auto");
  }
  return typeof option === "number" && !Number.isInteger(option) ? formatNumber(option) : String(option);
}

/**
 * Give the name of a size of a family as the catalogue writes it (for example "SAM 2.1 Hiera-T + DINOv2 ViT-S/14").
 * @param {Array<Object>} families - the family catalogue.
 * @param {string|undefined} family - the family id.
 * @param {string|undefined} variant - the variant id.
 * @returns {string} its label, or "" when the family or the variant is not in the catalogue.
 */
export function variantLabel(families, family, variant) {
  return families.find((item) => item.id === family)?.variants?.find((item) => item.id === variant)?.label ?? "";
}

/**
 * Find a variant of a family by its id, or by the variant of the backbone it names (`component_variant`
 * `convnext:tiny`): a run or a card of a memory family whose variants name a backbone keeps the backbone's id.
 * @param {Object|undefined} family - the family of the catalogue.
 * @param {string} id - the variant recorded.
 * @returns {Object|undefined} the variant, or undefined when the catalogue does not have it.
 */
export function findVariant(family, id) {
  const variants = family?.variants ?? [];
  return variants.find((item) => item.id === id) ?? variants.find((item) => String(item.component_variant ?? "").split(":")[1] === id);
}

/**
 * Join the name of a family and the label of its size, the size once: "DINOv2 memory · ViT-S/14", but only
 * the name when it already says the size.
 * @param {string} name - the name of the family.
 * @param {string} label - the label of the size, or "".
 * @returns {string} the name with its size.
 */
export function nameWithSize(name, label) {
  return !label || name.includes(label) ? name : `${name} · ${label}`;
}

/**
 * Give the families of the catalogue the screens may offer: the test ones (`fake-*`) are marked `test` when the
 * server runs with `CONTINUOUS_LEARNING_TEST_FAMILIES` (`test_families`), so `offered` keeps them; otherwise they
 * stay as they are and `offered` leaves them out.
 * @param {{families: Array<Object>, test_families?: boolean}} answer - the answer of `GET /api/families`.
 * @returns {Array<Object>} the families, the test ones marked when they may be offered.
 */
export function visibleFamilies(answer) {
  const families = answer?.families ?? [];
  return answer?.test_families ? families.map((family) => (family.id.startsWith(TEST_PREFIX) ? { ...family, test: true } : family)) : families;
}

/**
 * Keep the families a person can choose.
 * @param {Array<Object>} families - the families (`visibleFamilies`, or the answer of `GET /api/families`).
 * @param {string} functionality - the functionality of the annotation type worked on.
 * @returns {Array<Object>} its families, without the test ones unless they were marked by `visibleFamilies`.
 */
export function offered(families, functionality) {
  return families.filter((family) => family.functionality === functionality && (family.test === true || !family.id.startsWith(TEST_PREFIX)));
}

/**
 * Tell whether learning exists yet for an annotation kind (a kind with no family cannot learn: the models route
 * answers 422, so the Learn from examples button must not call it).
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
 * Tell whether a parameter is used with the values the other parameters have now: one with `x-only-with` (as the
 * trained blocks, used only with the Last blocks method) is not used until each parameter it names has its value.
 * @param {Object} spec - the spec of the parameter.
 * @param {Object} values - the typed values of the form, by name.
 * @returns {boolean} true when the parameter changes the result.
 */
export function paramInUse(spec, values) {
  return Object.entries(spec["x-only-with"] ?? {}).every(([name, value]) => values[name] === value);
}

/**
 * Give what a field shows for a value: empty for a number left to the model (null).
 * @param {*} value - the typed value.
 * @returns {string} the text of the field.
 */
export function fieldText(value) {
  return value === null || value === undefined ? "" : String(value);
}

/**
 * Check one value against the spec of its parameter.
 * @param {Object} spec - the spec (`type`, `minimum`, `maximum`, `enum`).
 * @param {*} value - what the person typed or chose (a number, a string or a boolean).
 * @returns {{code: string, params: Object}|null} the problem (`required`, `whole`, `min`, `max`, `choice`) or null.
 */
export function paramProblem(spec, value) {
  if (spec.type === "boolean" || (spec["x-auto"] && (value === "" || value === null))) {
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
 * @returns {*} a number for `integer` and `number` (and for a numeric enum), null for an empty field of a number the
 *   model may choose (`x-auto`), a boolean, or the text.
 */
export function typedValue(spec, value) {
  if (spec.type === "boolean") {
    return Boolean(value);
  }
  if (spec["x-auto"] && value === "") {
    return null;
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
 * Name the classes that have fewer examples than a class needs, in the order of the type.
 * @param {Object} state - the learn state of the type (`per_class`, `class_names`).
 * @param {number} minimum - examples a class needs.
 * @returns {string[]} the names of the classes below the minimum (the id of one that has no name).
 */
export function shortClassNames(state, minimum) {
  return Object.entries(state.per_class ?? {}).filter(([, count]) => count < minimum).map(([id]) => state.class_names?.[id] ?? id);
}

/**
 * Name the component that installs an extra, as Settings > Components names it.
 * @param {string} extra - the extra of a family.
 * @returns {string} the name, or the extra when it has none.
 */
export function extraName(extra) {
  return hasText(`ui.components.name.${extra}`) ? t(`ui.components.name.${extra}`) : extra;
}

/**
 * Say why a family cannot be chosen now.
 * @param {Object} family - a family of the catalogue.
 * @param {Object|null} state - the learn state of the type (`per_class`, `unit`, `min_classes`), or null while it
 *   is not read.
 * @returns {{key: string, params: Object}|null} a text key of `ui.models.reason.*` with its values, or null when
 *   the family can be used (the first problem wins: installation, device, licence, then the examples). For a type
 *   of boxes `needs.min_per_class` counts boxes, and `have` is the most boxes a class has.
 */
export function unavailableReason(family, state) {
  if (family.status === "needs_extra") {
    return { key: "needs_extra", params: { extra: family.extra, name: extraName(family.extra), missing: family.missing.join(", ") } };
  }
  if (family.status === "licence_gate") {
    return { key: "licence", params: { licence: licenceName(family.licence?.code) } };
  }
  if (family.licence?.verified === false) {
    return { key: "not_verified", params: {} };
  }
  if (family.needs?.source === DETECTION && state && !state.detection_ready) {
    return { key: "no_detection", params: {} };
  }
  if (family.approach === "derived" && state?.derived?.available === false) {
    return { key: `derived_${state.derived.reason}`, params: {} };
  }
  const needed = family.needs?.min_per_class ?? 1;
  if (!state || classesWith(state.per_class, needed) >= (state.min_classes ?? 2)) {
    return null;
  }
  if (state.unit === BOXES_UNIT) {
    return { key: "few_boxes", params: { per_class: needed, have: Math.max(0, ...Object.values(state.per_class ?? {})) } };
  }
  const names = shortClassNames(state, needed);
  const none = Object.keys(state.per_class ?? {}).length === 0;
  return { key: names.length > 0 ? "few_examples" : (none ? "no_classes" : "few_classes"), params: { per_class: needed, minimum: state.min_classes ?? 2, names: formatList(names) } };
}

/** The English phrases of the manifests, longest first, with the key of their text (`ui.models.licence.text.<key>`). */
const LICENCE_PHRASES = [
  ["ImageNet terms of access (non-commercial research and educational use)", "imagenet_terms"],
  ["research and other non-commercial use only", "research_only"],
  ["research and other non-commercial use", "research"],
  ["not stated by torchvision", "not_stated"],
  ["penalty images:", "penalty_images"],
];
const LICENCE_ESCAPED = LICENCE_PHRASES.map(([phrase]) => phrase.replace(/[.*+?^$()|[\]/\\]/g, "\\$&"));
const LICENCE_PATTERN = new RegExp(`${LICENCE_ESCAPED.join("|")}|[\\w.]+-license\\b`, "g");

/**
 * Write a licence as a person reads it, in the language of the interface: the id of a manifest such as
 * "dinov3-license" becomes "DINOv3 License" (the texts `ui.models.licence.name.<id>`), and the English phrases of a
 * manifest ("not stated by torchvision") become their texts `ui.models.licence.text.<key>`; a name that is already
 * readable ("Apache-2.0") stays as it is.
 * @param {string|null|undefined} text - a licence, or a list of them, as the manifest or the server says it.
 * @returns {string} the same text with each raw id or phrase replaced by its readable text.
 */
export function licenceName(text) {
  return String(text ?? "").replace(LICENCE_PATTERN, (found) => {
    const key = LICENCE_PHRASES.find(([phrase]) => phrase === found)?.[1];
    const textKey = key ? `ui.models.licence.text.${key}` : `ui.models.licence.name.${found}`;
    return hasText(textKey) ? t(textKey) : found;
  });
}

/**
 * Give the chips of the licence of a family, as the manifest says it (never made up here).
 * @param {Object} family - a family of the catalogue (`licence.kind`, `code`, `gated`, `research_only`, `verified`).
 * @returns {Array<{key: string, params: Object, tone: string, icon: string|null}>} the text key of each chip
 *   (`ui.models.licence.*`) with its values, its tone class and its icon.
 */
export function licenceChips(family) {
  const licence = family.licence ?? {};
  const chips = [];
  if (licence.gated) {
    chips.push({ key: "gated", params: { code: licenceName(licence.code) }, tone: "badge-warn", icon: "lock" });
  } else if (licence.kind === "permissive") {
    chips.push({ key: "permissive", params: { code: licenceName(licence.code) }, tone: "", icon: null });
  } else if (licence.code) {
    chips.push({ key: "other", params: { code: licenceName(licence.code) }, tone: "", icon: null });
  }
  if (licence.research_only) {
    chips.push({ key: "research_only", params: {}, tone: "badge-warn", icon: "warning" });
  }
  if (licence.verified === false) {
    chips.push({ key: "not_verified", params: {}, tone: "badge-warn", icon: "question" });
  }
  return chips;
}

/**
 * Give the licence of the code of a family and, when it differs, the licence of its weights (FROST, for instance, has
 * Apache-2.0 code and weights under the DINOv3 licence), as the manifest says them.
 * @param {Object} family - a family of the catalogue (`licence.code`, `licence.weights`).
 * @returns {{code: string, weights: string|null}} the code licence ("" when unknown) and the weights licence, or null
 *   when it is the same as the code licence, not given or "none" (a family that downloads no weights).
 */
export function licenceParts(family) {
  const code = family.licence?.code ?? "";
  const weights = family.licence?.weights ?? null;
  const own = weights && weights !== code && weights !== "none";
  return { code: licenceName(code), weights: own ? licenceName(weights) : null };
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
 * Give what breaks a tie between two epochs, higher being better: the validation loss turned around, else the
 * overlap or certainty the fine-tuning records.
 * @param {Object} row - an epoch.
 * @returns {number} the tie-breaker, -Infinity when the epoch records none.
 */
function tieBreaker(row) {
  return row.val_loss !== undefined ? -row.val_loss : (row.val_iou ?? row.val_certainty ?? -Infinity);
}

/**
 * Find the epoch with the best value of a validation measure; on a tie, the one the fine-tuning keeps: the lower
 * validation loss (`val_loss`), else the higher tie-breaker the epochs record (`val_iou` or `val_certainty`).
 * @param {Array<Object>} history - the epochs (`epoch` and the measure, `val_macro_f1` by default).
 * @param {string} [key] - the field of the measure (`val_miou`, `val_ap50`...; see `metricOf` in run-chart).
 * @returns {number|null} the epoch number, or null for an empty history.
 */
export function bestEpoch(history, key = "val_macro_f1") {
  let best = null;
  for (const row of history ?? []) {
    if (best === null || row[key] > best[key] || (row[key] === best[key] && tieBreaker(row) > tieBreaker(best))) {
      best = row;
    }
  }
  return best === null ? null : best.epoch;
}

/** The groups of networks, in the order shown (`GROUPS` of `ml/catalog/families.py`); `other` holds a family that names none
 * and Domain is always last. */
const GROUP_ORDER = ["dino", "clip", "distilled", "cnn", "other", "domain"];
/** The least networks of a type that are shown under families (the picker is one flat list below that). */
const GROUP_MIN_NETWORKS = 6;

/**
 * Give the group of a network (a family of the catalogue), `other` when it names none.
 * @param {Object} network - a family of the catalogue.
 * @returns {string} its group id.
 */
export function groupOf(network) {
  return GROUP_ORDER.includes(network.group) ? network.group : "other";
}

/**
 * Tell whether the networks of a type are shown under families: 6 or more networks (disabled ones count) and at least
 * 2 groups that hold 2 or more each; otherwise one flat list.
 * @param {Array<Object>} networks - the networks offered for the type.
 * @returns {boolean} true for the grouped mode.
 */
export function shouldGroup(networks) {
  if (networks.length < GROUP_MIN_NETWORKS) {
    return false;
  }
  const sizes = new Map();
  for (const network of networks) {
    sizes.set(groupOf(network), (sizes.get(groupOf(network)) ?? 0) + 1);
  }
  return [...sizes.values()].filter((size) => size >= 2).length >= 2;
}

/**
 * Put the networks under their groups, in the order of the groups.
 * @param {Array<Object>} networks - the networks offered for the type.
 * @param {Function} reason - gives why a network cannot be chosen now, or null.
 * @returns {Array<{id: string, networks: Array<Object>, usable: number}>} the groups that hold a network, each with its
 *   networks and how many can be chosen now.
 */
export function groupNetworks(networks, reason) {
  return GROUP_ORDER.map((id) => {
    const members = networks.filter((network) => groupOf(network) === id);
    return { id, networks: members, usable: members.filter((network) => reason(network) === null).length };
  }).filter((group) => group.networks.length > 0);
}

/**
 * The place of a network in the order of a list: 0 the recommended one, 1 a usable one that learns from examples, 2 a
 * fine-tuning one, 3 one that cannot be chosen.
 * @param {Object} network - the network.
 * @param {Function} reason - gives why a network cannot be chosen now, or null.
 * @param {string} kind - the kind of the chosen device.
 * @returns {number} the rank.
 */
function networkRank(network, reason, kind) {
  if (reason(network) !== null) {
    return 3;
  }
  if ((network.recommended_for ?? []).includes(kind)) {
    return 0;
  }
  return network.approach === FINETUNE ? 2 : 1;
}

/**
 * Order the networks of a list: the recommended one, then the usable ones (those that learn from examples before the
 * fine-tuning ones), then the ones that cannot be chosen; each part keeps the order given.
 * @param {Array<Object>} networks - the networks.
 * @param {Function} reason - gives why a network cannot be chosen now, or null.
 * @param {string} kind - the kind of the chosen device.
 * @returns {Array<Object>} a sorted copy.
 */
export function orderNetworks(networks, reason, kind) {
  const rank = (item) => networkRank(item.network, reason, kind);
  return networks.map((network, index) => ({ network, index })).sort((a, b) => rank(a) - rank(b) || a.index - b.index).map((item) => item.network);
}

/**
 * Pick the network the picker starts with: the one recommended on the device when it can be chosen, else the first
 * usable one in the order of the groups; never one of the `domain` group unless nothing else can be chosen.
 * @param {Array<Object>} networks - the networks offered for the type.
 * @param {Function} reason - gives why a network cannot be chosen now, or null.
 * @param {string} kind - the kind of the chosen device.
 * @param {Function} [prefer] - tells a network the rule of the type puts first (a family that derives boxes from a
 *   region model the project already has); the first usable one it names wins.
 * @returns {Object|null} the network, or null when none can be chosen.
 */
export function recommendedNetwork(networks, reason, kind, prefer = () => false) {
  const usable = networks.filter((network) => reason(network) === null);
  const preferred = usable.find((network) => prefer(network));
  if (preferred) {
    return preferred;
  }
  const named = usable.find((network) => (network.recommended_for ?? []).includes(kind));
  if (named) {
    return named;
  }
  const ordered = groupNetworks(usable, () => null).flatMap((group) => orderNetworks(group.networks, () => null, kind));
  return ordered.find((network) => groupOf(network) !== "domain") ?? ordered[0] ?? null;
}

/**
 * Read the choice of the picker from the query of the address (`family`, `network`, `size`), dropping what is not
 * offered: an unknown group, a network of another type, a size the network does not have.
 * @param {Object<string, string>} query - the query of the address.
 * @param {Array<Object>} networks - the networks offered for the type.
 * @returns {{group: string|null, network: string|null, size: string|null}} what can be used.
 */
export function readChoice(query, networks) {
  const network = networks.find((item) => item.id === query.network) ?? null;
  const group = GROUP_ORDER.includes(query.family) ? query.family : network ? groupOf(network) : null;
  const size = network && network.variants.some((variant) => variant.id === query.size) ? query.size : null;
  return { group: network && groupOf(network) !== group ? groupOf(network) : group, network: network?.id ?? null, size };
}

/**
 * Write the choice of the picker as query pairs (the parameters never go in the address).
 * @param {{group: string|null, network: string|null, size: string|null}} choice - the choice.
 * @returns {Object<string, string>} `{family, network, size}` without the empty ones (the tab is in the path).
 */
export function writeChoice(choice) {
  const pairs = { family: choice.group ?? "", network: choice.network ?? "", size: choice.size ?? "" };
  return Object.fromEntries(Object.entries(pairs).filter(([, value]) => value !== ""));
}
