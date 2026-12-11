/**
 * The hint of the "Import a folder" dialog for a folder that looks like a dataset with one folder per class.
 *
 * When the path in the field has two or more subfolders, the hint says so and offers "Import a labeled dataset",
 * which reads the class of each image from its folder name ("Import a folder" brings the images without labels).
 * It only lists the subfolders of the folder the person typed or picked (`GET /api/browse`); a path the server
 * refuses shows nothing here, because the import itself explains it.
 * @module components/folder-hint
 */

import { api } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";

/** Subfolders from which a folder looks like one folder per class. */
const MIN_SUBFOLDERS = 2;

/**
 * Make the hint of a path field.
 * @param {Object} options - what to build.
 * @param {HTMLInputElement} options.input - the folder field; the hint reads it when it changes.
 * @param {Function} options.onLabeled - called when the person asks for the labeled import (the dialog closes first).
 * @returns {{element: HTMLElement}} the hint (hidden until the folder looks like one folder per class).
 */
export function createFolderHint({ input, onLabeled }) {
  const s = { input, onLabeled, token: 0 };
  s.text = el("span", { class: "muted" });
  s.button = el("button", { type: "button", class: "btn btn-link btn-sm", text: t("ui.data.folder.labeled_go"), onclick: () => s.onLabeled() });
  s.element = el("p", { class: "folder-hint", id: "folder-labeled-hint", role: "status", hidden: true }, s.text, " ", s.button);
  input.addEventListener("change", () => check(s));
  check(s);
  return { element: s.element };
}

/**
 * Look at the folder in the field and show or hide the hint.
 * @param {Object} s - the state of the hint.
 */
async function check(s) {
  const mine = ++s.token;
  const path = s.input.value.trim();
  if (path === "") {
    s.element.hidden = true;
    return;
  }
  let count = 0;
  try {
    const listing = await api(`/api/browse?${new URLSearchParams({ path })}`, { quiet: true });
    count = listing.entries.length;
  } catch (failure) {
    count = 0;  // the server refuses the path: the import explains it, not the hint
  }
  if (mine !== s.token) {
    return;
  }
  s.text.textContent = t("ui.data.folder.labeled_hint", { count });
  s.element.hidden = count < MIN_SUBFOLDERS;
}
