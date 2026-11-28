/**
 * The list of projects offered on Data and Label when no project is current: every project, newest first, one
 * button each. With many projects a search box (accents and case ignored) narrows the list, so none is hidden
 * and none is far away.
 * @module components/project-picker
 */

import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { searchByName } from "../shell/search.js";

/** From this many projects on, the list gets a search box. */
export const SEARCH_FROM = 8;

/**
 * Fill an element with the projects to pick from.
 * @param {HTMLElement} host - the element to fill (it is emptied first).
 * @param {Array<{id: string, name: string}>} projects - the projects in creation order (the list shows the newest first).
 * @param {Function} onPick - called with the project the person chose.
 */
export function renderProjectPicker(host, projects, onPick) {
  const newest = [...projects].reverse();
  const list = el("div", { class: "chips project-picker-list" });
  const status = el("p", { class: "sr-only", role: "status", "aria-live": "polite" });

  /**
   * Draw the buttons of the projects that match the text typed.
   * @param {string} query - the text in the search box ("" shows all).
   */
  function paint(query) {
    const shown = searchByName(newest, query);
    list.replaceChildren(
      ...shown.map((project) =>
        el("button", {
          type: "button",
          class: "btn btn-primary",
          title: project.name,
          text: t("ui.data.pick.open", { name: project.name }),
          onclick: () => onPick(project),
        }),
      ),
    );
    if (shown.length === 0) {
      list.append(el("p", { class: "muted", text: t("ui.projects.pick_none", { query }) }));
    }
    status.textContent = query === "" ? "" : t("ui.projects.pick_found", { count: shown.length });
  }

  const parts = [];
  if (newest.length >= SEARCH_FROM) {
    const input = el("input", {
      type: "search",
      class: "input",
      autocomplete: "off",
      "aria-label": t("ui.projects.pick_search", { count: newest.length }),
      placeholder: t("ui.projects.pick_search", { count: newest.length }),
    });
    input.addEventListener("input", () => paint(input.value));
    parts.push(input, status);
  }
  parts.push(list);
  host.replaceChildren(el("div", { class: "project-picker" }, ...parts));
  paint("");
}
