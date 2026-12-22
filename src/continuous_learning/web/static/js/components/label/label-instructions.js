/**
 * The **Instructions** button of the Label header: it shows the labeling instructions of the project (written in
 * Settings) in a dialog. The dialog opens by itself the first time a person opens Label on the project, and again
 * after the instructions change. Without instructions the button stays hidden.
 * @module components/label-instructions
 */

import { openDialog } from "../../shell/dialog.js";
import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";
import { readSetting, writeSetting } from "../../shell/store.js";

/**
 * Give a short fingerprint of a text, so a change of the instructions opens them again.
 * @param {string} text - the text.
 * @returns {string} the fingerprint (the length and a 32-bit hash).
 */
export function fingerprint(text) {
  let hash = 5381;
  for (let i = 0; i < text.length; i += 1) {
    hash = ((hash * 33) ^ text.charCodeAt(i)) >>> 0;
  }
  return `${text.length}.${hash.toString(36)}`;
}

/**
 * Show the instructions in a dialog.
 * @param {{name: string, instructions: string}} project - the project.
 * @returns {{element: HTMLDialogElement, close: Function}} the dialog.
 */
export function showInstructions(project) {
  return openDialog({
    title: t("ui.label.instructions.title", { name: project.name }),
    body: el("div", { class: "label-instructions prose", text: project.instructions }),
  });
}

/**
 * Show the button when the project has instructions, and open them once per version of the text.
 * @param {HTMLButtonElement} button - the button of the header.
 * @param {{id: string, name: string, instructions?: string}} project - the project.
 * @param {AbortSignal} signal - aborted when the person leaves the page.
 */
export function mountInstructions(button, project, signal) {
  const text = project.instructions ?? "";
  button.hidden = text === "";
  if (button.hidden) {
    return;
  }
  button.addEventListener("click", () => showInstructions(project), { signal });
  const key = `instructions-seen.${project.id}`;
  const seen = fingerprint(text);
  if (readSetting(key) !== seen) {
    writeSetting(key, seen);
    showInstructions(project);
  }
}
