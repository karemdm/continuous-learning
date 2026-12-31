/**
 * The state of a project whose data file is damaged, on the pages that need it (Overview and Data): which file it is,
 * that the project cannot be used until it is fixed, and the ways out (restore the file, export what can be read, move
 * the project to the trash). The pages show this instead of counts and lists that would say the project is empty.
 * @module components/damaged-project
 */

import { api } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { icon } from "../shell/icons.js";
import { t } from "../shell/i18n.js";
import { showToast } from "../shell/toast.js";
import { openArchiveExportDialog } from "./archive-dialogs.js";
import { trashDialog } from "./damaged-folders.js";

/** The code of the API for a file that cannot be read. */
const DAMAGED_CODE = "damaged_file";
/** The elements that wait for a change of language to draw the notice again. */
const armed = new WeakSet();

/**
 * Name the file of a project folder that an error says cannot be read.
 * @param {Error} error - the error of a call.
 * @returns {string|null} the name of the file (for example `tasks.json`); null for any other error, and for a file the
 *   API does not name (a label).
 */
export function damagedFile(error) {
  return error?.code === DAMAGED_CODE && typeof error.params?.file === "string" ? error.params.file : null;
}

/**
 * Read the tasks of a project, which every page about its images needs, and find out whether they can be read.
 * @param {{id: string, type: string}} project - the project, with the annotation type worked on.
 * @returns {Promise<{tasks: Object|null, file: string|null}>} the answer of `GET .../tasks` (null when it failed) and
 *   the name of the damaged file (null when the project can be read, or the read failed for another reason, which the
 *   page shows in its own way).
 */
export async function readTasksOrDamage(project) {
  try {
    return { tasks: await api(`/api/projects/${project.id}/tasks?type=${encodeURIComponent(project.type)}`, { quiet: true }), file: null };
  } catch (error) {
    return { tasks: null, file: damagedFile(error) };
  }
}

/**
 * Build one way out: the button and a line that says what it does.
 * @param {string} label - the text of the button.
 * @param {string} hint - what it does.
 * @param {Function} onclick - called when the button is pressed.
 * @returns {HTMLLIElement} the item.
 */
function wayOut(label, hint, onclick) {
  return el(
    "li",
    {},
    el("button", { type: "button", class: "btn btn-secondary btn-sm", text: label, onclick }),
    " ",
    el("span", { class: "muted", text: hint }),
  );
}

/**
 * Draw the notice of a damaged file.
 * @param {HTMLElement} host - the element to fill (it is shown).
 * @param {Object} data - what the notice needs.
 * @param {{id: string, name: string}} data.project - the project.
 * @param {string} data.file - the name of the damaged file.
 * @param {Function} data.onTrashed - called after the project was moved to the trash.
 */
export function drawDamagedProject(host, { project, file, onTrashed }) {
  if (!armed.has(host)) {
    armed.add(host);
    document.addEventListener(
      "cl:language",
      () => {
        armed.delete(host);
        if (host.isConnected) {
          drawDamagedProject(host, { project, file, onTrashed });  // the words change with the language
        }
      },
      { once: true },
    );
  }
  host.hidden = false;
  host.replaceChildren(
    el(
      "div",
      { class: "notice notice-danger", role: "alert", id: "damaged-project" },
      el("h2", { class: "section-title" }, icon("warning"), el("span", { text: t("ui.damaged.title", { file }) })),
      el("p", { text: t("ui.damaged.body", { file }) }),
      el("p", { text: t("ui.damaged.restore", { file }) }),
      el(
        "ul",
        { class: "damaged-ways", "aria-label": t("ui.damaged.ways") },
        wayOut(t("ui.damaged.export"), t("ui.damaged.export_hint"), () => openArchiveExportDialog(project, () => showToast(t("ui.damaged.exporting"), { kind: "ok" }))),
        wayOut(t("ui.damaged.trash"), t("ui.damaged.trash_hint"), () => trashDialog({ id: project.id }, onTrashed)),
      ),
    ),
  );
}
