/**
 * The model the Learn button of Data and Label uses: the family and the size last chosen in Models > Train for a type
 * that learns with that button, kept in this browser, or the recommended family when nothing was chosen there.
 * @module components/train-choice
 */

import { localized, offered, variantLabel } from "../shell/families.js";
import { t } from "../shell/i18n.js";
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
  return choice && offered(s.families, s.type).some((item) => item.id === choice.family) ? choice : {};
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
  const chosen = choice ? list.find((item) => item.id === choice.family) : undefined;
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
