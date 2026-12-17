/**
 * The chip **Versions** of the activity panel: the history of the versions of the project open, newest first. A
 * version made (and whether it learned on its own), made current or deleted, and learning on its own switched on
 * or off, each with its type, its time and its note, and a link to Models > Versions. It is read from
 * `GET /api/projects/{id}/version-history`, which keeps more than the jobs of the queue.
 * @module shell/activity-versions
 */

import { api } from "./api.js";
import { currentProject } from "./current-project.js";
import { el } from "./dom.js";
import { formatDate } from "./format.js";
import { t } from "./i18n.js";
import { modelsHref } from "./routes.js";

/** The rows shown at most. */
export const MAX_VERSION_ROWS = 50;

/** The text of each event; a version made on its own has its own text. */
const EVENT_TEXTS = {
  made: "ui.activity.versions.made",
  made_auto: "ui.activity.versions.made_auto",
  current: "ui.activity.versions.current",
  deleted: "ui.activity.versions.deleted",
  auto_learn_on: "ui.activity.versions.auto_on",
  auto_learn_off: "ui.activity.versions.auto_off",
};

/**
 * Say what happened, as the row names it.
 * @param {{event: string, version: number|null, auto?: boolean}} event - the event of the API.
 * @returns {string} the text ("m3 made current"), or the event itself when it has no text.
 */
export function eventText(event) {
  const key = EVENT_TEXTS[event.event === "made" && event.auto ? "made_auto" : event.event];
  return key ? t(key, { model: event.version ?? "–" }) : event.event;
}

/**
 * Build the row of one event.
 * @param {string} projectId - the project.
 * @param {{event: string, type: string, version: number|null, at: string, auto?: boolean}} event - the event.
 * @param {Object<string, string>} notes - the note of each version.
 * @param {boolean} manyTypes - the project has more than one type, so the row names it.
 * @returns {HTMLElement} the list item.
 */
export function eventRow(projectId, event, notes, manyTypes) {
  const name = el("a", { href: modelsHref(projectId, "versions"), "data-activity-link": "", text: eventText(event) });
  const note = event.version !== null && event.event !== "deleted" ? notes[String(event.version)] : null;
  return el(
    "li",
    { class: "activity-row", "data-version-event": event.event },
    el(
      "span",
      { class: "activity-kind" },
      name,
      note ? el("span", { class: "activity-phase muted", text: note }) : null,
      event.at ? el("span", { class: "activity-phase muted", text: formatDate(event.at) }) : null,
    ),
    el("span", { class: "activity-project muted", text: manyTypes ? t(`ui.type.${event.type}.chip`) : "" }),
  );
}

/**
 * Draw the history of the versions of the project open in the list.
 * @param {HTMLElement} list - the list of the panel.
 * @returns {Promise<void>} resolves when drawn (a failed read says so in the list).
 */
export async function drawVersionHistory(list) {
  const project = currentProject();
  if (!project) {
    list.replaceChildren(el("li", { class: "menu-empty muted", text: t("ui.activity.versions.no_project") }));
    return;
  }
  let answer;
  try {
    answer = await api(`/api/projects/${project.id}/version-history`, { quiet: true });
  } catch (error) {
    list.replaceChildren(el("li", { class: "menu-empty muted", text: t("ui.activity.versions.unreadable") }));
    return;
  }
  if (!list.isConnected || list.dataset.showing !== "versions") {
    return;  // the person chose another chip meanwhile
  }
  const manyTypes = (project.types?.length ?? 1) > 1;
  const rows = answer.events.slice(0, MAX_VERSION_ROWS).map((event) => eventRow(project.id, event, answer.notes, manyTypes));
  list.replaceChildren(...(rows.length > 0 ? rows : [el("li", { class: "menu-empty muted", text: t("ui.activity.versions.none") })]));
}
