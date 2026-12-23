/**
 * The short start of Models > Train for a first learning: one sentence that says what will happen (the examples and
 * the network already chosen, the recommended one) above the Learn button, and "Choose another network", which opens
 * the full chooser. Once a person opened it in a project, the chooser opens at once there the next times.
 * @module components/train-brief
 */

import { el } from "../shell/dom.js";
import { localized, variantLabel } from "../shell/families.js";
import { t } from "../shell/i18n.js";
import { readSetting, writeSetting } from "../shell/store.js";

/**
 * Give the name of the setting that keeps the chooser open in a project.
 * @param {string} projectId - the project.
 * @returns {string} the key, without the prefix of the store.
 */
function openKey(projectId) {
  return `train_chooser_${projectId}`;
}

/**
 * Tell whether Train starts short: no version learned yet for the type, no network named by the address and the
 * chooser never opened in this project.
 * @param {string} projectId - the project.
 * @param {Array<Object>} models - the version cards of the type.
 * @param {Object<string, string>} query - the query of the address.
 * @returns {boolean} true for the short start.
 */
export function startsBrief(projectId, models, query) {
  return models.length === 0 && !query.network && readSetting(openKey(projectId), "") !== "1";
}

/**
 * Name a network once: the family and its size, the size taking the place of the part in brackets of the family
 * name when it already says it ("Detection by example (SAM 2.1 + DINOv2)" and "SAM 2.1 Hiera-T + DINOv2 ViT-S/14").
 * @param {string} name - the name of the family.
 * @param {string} size - the name of the size, or "".
 * @returns {string} for example "Detection by example (SAM 2.1 Hiera-T + DINOv2 ViT-S/14)".
 */
export function networkName(name, size) {
  if (!size) {
    return name;
  }
  const found = name.match(/^(.*\S)\s*\(([^()]*)\)$/);
  const words = found ? found[2].split(/[\s+,]+/).filter(Boolean) : [];
  return words.length > 0 && words.every((word) => size.includes(word)) ? `${found[1]} (${size})` : `${name} (${size})`;
}

/**
 * Write the sentence of the short start.
 * @param {{family: Object|null, variant: string, families: Array<Object>, examples: string, recommended: boolean}} what -
 *   the family and size chosen, the catalogue (for the name of the size), the examples already worded ("40 examples")
 *   and whether the family is the recommended one.
 * @returns {string} for example "Learns from 40 examples with DINOv2 memory (ViT-S/14), the recommended choice."
 */
export function briefText({ family, variant, families, examples, recommended }) {
  const network = networkName(localized(family?.name), variantLabel(families, family?.id, variant));
  return t(recommended ? "ui.models.train.brief.recommended" : "ui.models.train.brief.text", { examples, network });
}

/**
 * Explain the network of the short start in plain words, for its tooltip: what the family does, then what its size is.
 * @param {{family: Object|null, variant: string, families: Array<Object>}} what - the family and size chosen and the
 *   catalogue.
 * @returns {string} the explanation, or "" with no family.
 */
export function briefHelp({ family, variant, families }) {
  if (!family) {
    return "";
  }
  const size = variantLabel(families, family.id, variant);
  return [localized(family.summary), size ? t("ui.models.train.brief.size_help", { size }) : ""].filter(Boolean).join(" ");
}

/**
 * Open the full chooser and keep it open in the project.
 * @param {string} projectId - the project.
 * @param {Function} onOpen - what opens the chooser.
 */
function openChooser(projectId, onOpen) {
  writeSetting(openKey(projectId), "1");
  onOpen();
}

/**
 * Create the short start.
 * @param {{projectId: string, onOpen: Function}} options - the project and what opens the full chooser.
 * @returns {{element: HTMLElement, text: HTMLElement, button: HTMLElement}} the block, its sentence (filled by the
 *   panel at each paint) and the "Choose another network" button.
 */
export function createTrainBrief({ projectId, onOpen }) {
  const text = el("p", { class: "train-brief-text" });
  const button = el("button", { type: "button", class: "btn btn-link btn-sm train-brief-other", text: t("ui.models.train.brief.other"), onclick: () => openChooser(projectId, onOpen) });
  return { element: el("div", { class: "train-brief" }, text, button), text, button };
}
