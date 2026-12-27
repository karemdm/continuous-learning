/**
 * The empty state that takes the place of the Label screen (no classes yet, no images yet, all kept).
 * It is written again when the language changes, from the keys it was shown with, until the person leaves the page.
 * @module components/label/label-empty
 */

import { sectionHref } from "../../shell/current-project.js";
import { t } from "../../shell/i18n.js";
import { noWorkKey } from "./label-scope.js";

/** The title of each empty state of the screen, by the key of its sentence. */
const EMPTY_TITLES = {
  "ui.label.no_classes": "ui.label.no_classes_title",
  "ui.label.nothing_yet": "ui.label.nothing_yet_title",
  "ui.label.no_images": "ui.label.no_images_title",
  "ui.label.all_kept": "ui.label.all_kept_title",
  "ui.label.all_kept_task": "ui.label.all_kept_title",
  "ui.label.all_kept_job": "ui.label.all_kept_title",
};

/**
 * Write the texts of the empty state from the keys it carries.
 * @param {Element} root - the root of the screen.
 */
function paintLabelEmpty(root) {
  const box = root.querySelector("#label-empty");
  const { textKey, linkKey } = box?.dataset ?? {};
  if (!textKey) {
    return;
  }
  root.querySelector("#label-empty-title").textContent = t(EMPTY_TITLES[textKey]);
  root.querySelector("#label-empty-text").textContent = t(textKey);
  root.querySelector("#label-empty-link").textContent = t(linkKey);
}

/**
 * Show a sentence and a link instead of the screen.
 * @param {Element} root - the root of the screen.
 * @param {AbortSignal} signal - aborted when the person leaves the page.
 * @param {string} textKey - the text.
 * @param {string} linkKey - the text of the link.
 * @param {string} href - where the link goes.
 */
export function showLabelEmpty(root, signal, textKey, linkKey, href) {
  const box = root.querySelector("#label-empty");
  box.dataset.textKey = textKey;
  box.dataset.linkKey = linkKey;
  paintLabelEmpty(root);
  root.querySelector("#label-empty-link").setAttribute("href", href);
  box.hidden = false;
  document.addEventListener("cl:language", () => paintLabelEmpty(root), { signal });
}

/**
 * Show why there is nothing to label when that is so: no classes (and maybe no images either), or no images to label.
 * @param {Element} root - the root of the screen.
 * @param {AbortSignal} signal - aborted when the person leaves the page.
 * @param {{total_images: number, kept?: number}} summary - the numbers of the screen (`readOpening`).
 * @param {Array} classes - the classes of the project.
 * @param {{task: number, job: number|null}|null} scope - the task or the job, or null for the whole project.
 * @returns {boolean} true when an empty state was shown in place of the screen.
 */
export function showNoWork(root, signal, summary, classes, scope) {
  if (classes.length === 0) {
    // no classes and no images: both steps at once
    const key = summary.total_images === 0 ? "ui.label.nothing_yet" : "ui.label.no_classes";
    showLabelEmpty(root, signal, key, "ui.label.go_project", sectionHref("settings", null, null, { focus: "classes" }));
    return true;
  }
  if (summary.total_images === 0) {
    showLabelEmpty(root, signal, noWorkKey(summary, scope), "ui.label.go_data", sectionHref("data"));
    return true;
  }
  return false;
}
