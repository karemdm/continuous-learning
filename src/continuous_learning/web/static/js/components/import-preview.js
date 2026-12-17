/**
 * What the second dialog of the labelled imports (classes from folders or a CSV; boxes, polygons and masks) shares:
 * reading the preview again after a setting changed, the note of the common prefix of the names and the list of the
 * classes the import will create.
 * @module components/import-preview
 */

import { ApiError, errorText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";

/** How many names of new classes the summary lists before "…". */
const NEW_NAMES_SHOWN = 6;

/**
 * Read the preview again after a setting changed; an answer that came after a newer request is dropped.
 * @param {Object} s - the state of the dialog (`project`, `state`, `serial`, `current`, `failure`).
 * @param {Function} request - `(projectId, state) => Promise<Object>`, the preview of the source.
 * @param {Function} onRead - called with `s` once `s.current` holds the new preview.
 * @returns {Promise<void>} resolves when the preview is shown or the refusal is written.
 */
export async function reloadPreview(s, request, onRead) {
  s.serial += 1;
  const mine = s.serial;
  s.failure.textContent = "";
  try {
    const data = await request(s.project.id, s.state);
    if (mine === s.serial) {
      s.current = data;
      onRead(s);
    }
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    s.failure.textContent = errorText(error);
  }
}

/**
 * Show the note of the prefix every name shares, with the button that strips it or keeps it.
 * @param {Object} s - the state of the dialog (`prefix`, `current`, `state`).
 * @param {Function} reload - called with `s` after the button changed `state.stripPrefix`.
 */
export function paintPrefix(s, reload) {
  const found = s.current.prefix;
  s.prefix.hidden = found === null;
  if (found === null) {
    return;
  }
  s.prefix.replaceChildren(
    el("span", { text: t(s.state.stripPrefix ? "ui.labeled.prefix.applied" : "ui.labeled.prefix.found", { prefix: found }) }),
    el("button", {
      type: "button",
      class: "btn btn-secondary",
      text: t(s.state.stripPrefix ? "ui.labeled.prefix.keep" : "ui.labeled.prefix.strip", { prefix: found }),
      onclick: () => togglePrefix(s, reload),
    }),
  );
}

/**
 * Strip the common prefix of the names, or keep it, and read the preview again.
 * @param {Object} s - the state of the dialog.
 * @param {Function} reload - called with `s`.
 */
function togglePrefix(s, reload) {
  s.state.stripPrefix = !s.state.stripPrefix;
  reload(s);
}

/**
 * Write the end of the summary that names the classes the import creates.
 * @param {string[]} created - the names of the new classes.
 * @returns {string} " New classes: …" (with its leading space), or "" when there is none.
 */
export function newClassesText(created) {
  if (created.length === 0) {
    return "";
  }
  const names = created.slice(0, NEW_NAMES_SHOWN).join(", ") + (created.length > NEW_NAMES_SHOWN ? "…" : "");
  return ` ${t("ui.labeled.summary_new", { count: created.length, names }).replace("….", "…")}`;  // one stop, not two
}
