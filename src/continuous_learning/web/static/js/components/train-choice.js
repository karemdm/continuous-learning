/**
 * The model the Learn button of Data and Label uses: the family and the size last chosen in Models > Train for a type
 * that learns with that button, kept in this browser, or the recommended family when nothing was chosen there; and
 * the choice of the Train picker kept in the address.
 * @module components/train-choice
 */

import { localized, offered, unavailableReason, variantLabel, writeChoice } from "../shell/families.js";
import { t } from "../shell/i18n.js";
import { modelsHref, parseHash, readQuery } from "../shell/routes.js";
import { readSetting, writeSetting } from "../shell/store.js";

/** The types whose Learn button of Data and Label learns at once (`POST .../learn`) with a family chosen in Train. */
const LEARN_TYPES = new Set(["anomaly", "classification"]);

/**
 * Give the name of the setting that keeps the choice of a type.
 * @param {string} projectId - the project.
 * @param {string} type - the annotation type.
 * @returns {string} the key, without the prefix of the store.
 */
function choiceKey(projectId, type) {
  return `train_choice_${projectId}_${type}`;
}

/**
 * Keep the family and the size chosen in Train.
 * @param {string} projectId - the project.
 * @param {string} type - the annotation type.
 * @param {{family: string|null, variant: string}} choice - the choice of the picker.
 */
export function saveTrainChoice(projectId, type, choice) {
  if (choice.family && LEARN_TYPES.has(type)) {
    writeSetting(choiceKey(projectId, type), JSON.stringify({ family: choice.family, variant: choice.variant || undefined }));
  }
}

/**
 * Read the family and the size last chosen in Train.
 * @param {string} projectId - the project.
 * @param {string} type - the annotation type.
 * @returns {{family: string, variant?: string}|null} the choice, or null when none was kept (or it cannot be read).
 */
export function readTrainChoice(projectId, type) {
  try {
    const found = JSON.parse(readSetting(choiceKey(projectId, type), "null"));
    return typeof found?.family === "string" ? found : null;
  } catch (error) {
    return null;
  }
}

/**
 * Find the family kept from Train in the catalogue, when it can still be used (a family whose components were
 * removed, or whose licence is not accepted, is left out so the default is used instead of a failing learn).
 * @param {Array<Object>} families - the family catalogue.
 * @param {string} type - the annotation type.
 * @param {{family: string}|null} choice - what `readTrainChoice` gives.
 * @returns {Object|undefined} the family, or undefined.
 */
function usableChoice(families, type, choice) {
  const found = choice ? offered(families, type).find((item) => item.id === choice.family) : undefined;
  return found && !unavailableReason(found, null) ? found : undefined;
}

/**
 * Give the fields a Learn button sends: what its page gives (Train), else the family and the size kept from Train
 * while the catalogue still offers that family, else nothing (the server takes its default family).
 * @param {{getOptions: Function|null, projectId: string, type: string, families: Array<Object>}} s - the state of the
 *   learn panel.
 * @returns {Object} the body fields of `POST .../learn` (and the `family` the learn state is read for).
 */
export function panelOptions(s) {
  if (s.getOptions) {
    return s.getOptions();
  }
  const choice = LEARN_TYPES.has(s.type) ? readTrainChoice(s.projectId, s.type) : null;
  return usableChoice(s.families, s.type, choice) ? choice : {};
}

/**
 * Give the size a family starts with on every device, or "" when it depends on the device.
 * @param {Object} family - a family of the catalogue.
 * @returns {string} the variant id, or "".
 */
function steadyVariant(family) {
  const sizes = new Set(Object.values(family.defaults ?? {}).map((item) => item.variant));
  return sizes.size === 1 ? [...sizes][0] : "";
}

/**
 * Name the model the Learn button uses: the choice kept from Train, else the recommended family of the type.
 * @param {Array<Object>} families - the family catalogue (`GET /api/families`).
 * @param {string} type - the annotation type (its functionality).
 * @param {{family: string, variant?: string}|null} choice - what `readTrainChoice` gives.
 * @returns {{name: string, chosen: boolean}|null} the name ("Family · size") and whether it was chosen in Train, or null
 *   when the catalogue names no model for the type.
 */
export function learnModelName(families, type, choice) {
  const list = offered(families, type);
  const chosen = usableChoice(families, type, choice);
  const family = chosen ?? list.find((item) => (item.recommended_for ?? []).length > 0);
  if (!family) {
    return null;
  }
  const size = variantLabel(families, family.id, chosen ? choice?.variant : steadyVariant(family));
  return { name: [localized(family.name), size].filter(Boolean).join(" · "), chosen: Boolean(chosen) };
}

/**
 * Write the sentence the Learn button of Data and Label adds to its tooltip: the model it learns with.
 * @param {{getOptions: Function|null, projectId: string, type: string, families: Array<Object>}} s - the state of the
 *   learn panel.
 * @returns {string} the sentence, or "" on Train (its picker shows the model) and when no model can be named.
 */
export function modelNote(s) {
  if (s.getOptions || !LEARN_TYPES.has(s.type)) {
    return "";
  }
  const model = learnModelName(s.families, s.type, readTrainChoice(s.projectId, s.type));
  if (!model) {
    return "";
  }
  return model.chosen ? t("ui.learn.model_chosen", { name: model.name }) : t("ui.learn.model_recommended", { name: model.name });
}

/**
 * Keep the choice of the picker in the address without a new history entry (Back does not walk through clicks); the
 * address changes only while the Train tab is open, and only its own keys.
 * @param {string} projectId - the project.
 * @param {{group: string|null, network: string|null, size: string|null}} choice - the choice.
 */
export function placeChoice(projectId, choice) {
  const query = readQuery(window.location.hash);
  const tab = parseHash(window.location.hash).tab;
  if (query.run || (tab && tab !== "train")) {
    return;
  }
  window.history.replaceState(window.history.state, "", modelsHref(projectId, "train", writeChoice(choice)));
}

/**
 * Give the choice the picker starts with: the one of the address, else the family and the size last chosen here for
 * the type (the Learn button of Data and Label uses them).
 * @param {{id: string, type: string}} project - the project and the type worked on.
 * @returns {Object<string, string>} the query the picker reads.
 */
export function startQuery(project) {
  const query = readQuery(window.location.hash);
  const kept = query.network ? null : readTrainChoice(project.id, project.type);
  return kept ? { ...query, network: kept.family, size: kept.variant ?? "" } : query;
}
