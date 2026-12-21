/**
 * Settings: the annotation types of the project with their classes and labeled images, Change type for each, and
 * the types that can still be added. The head row of the small tables of the project pages is here too.
 * @module components/project-types
 */

import { ApiError, api, codeText, errorText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { labeledSummary } from "../shell/progress.js";
import { showToast } from "../shell/toast.js";
import { progressBar } from "./task-list.js";

/**
 * Build the head row of a small table.
 * @param {Array<{text: string, num?: boolean, hidden?: boolean}>} columns - the columns; `hidden` ones have a name
 *   for screen readers only.
 * @returns {HTMLElement} the `<thead>`.
 */
export function tableHead(columns) {
  return el(
    "thead",
    {},
    el(
      "tr",
      {},
      ...columns.map((column) =>
        el("th", { scope: "col", class: column.num ? "num" : column.hidden ? "col-actions" : null }, column.hidden ? el("span", { class: "sr-only", text: column.text }) : column.text),
      ),
    ),
  );
}

/**
 * Run a one-shot action with its button disabled, so a double click does not send it twice.
 * @param {HTMLButtonElement} button - the button that was pressed.
 * @param {Function} action - what to do; it may return a promise.
 * @returns {Promise<void>} resolves when the action ended and the button works again.
 */
async function addOnce(button, action) {
  button.disabled = true;
  try {
    await action();
  } finally {
    button.disabled = false;
  }
}

/**
 * Build the row of one annotation type: its classes, the images labeled in it and Change type (only for a type
 * that holds no work: another one cannot take the place of a type with labels, suggestions or versions).
 * @param {Object} item - the type of the project, with its `classes` and `labeled`.
 * @param {Object} counts - `images`, the images a person can label, and `kept`, the images kept to measure that
 *   carry a label of this type too.
 * @param {Function} onChange - called with a type id to open Change type for it.
 * @returns {HTMLElement} the `<tr>`.
 */
function typeRow(item, { images, kept }, onChange) {
  const name = t(`ui.type.${item.id}.chip`);
  return el(
    "tr",
    {},
    el("th", { scope: "row", text: name }),
    el("td", { class: "num", text: formatNumber(item.classes.length) }),
    el("td", { class: "num", text: labeledSummary(images + kept, item.labeled, kept) }),
    el("td", {}, progressBar(item.labeled, images, name)),
    el(
      "td",
      { class: "col-actions" },
      item.changeable === false
        ? el("span", { class: "muted type-locked", title: codeText("type_not_empty", { type: name }), text: t("ui.project.change_type.locked") })
        : el("button", { type: "button", class: "btn btn-ghost btn-sm type-change", "aria-label": t("ui.project.change_type.named", { type: name }), onclick: () => onChange(item.id) }, icon("sliders"), t("ui.project.menu.change_type")),
    ),
  );
}

/**
 * Draw the annotation types of the project and the ones that can be added.
 * @param {HTMLElement} host - the element to fill.
 * @param {Object} data - what the section needs.
 * @param {Object} data.project - the project with its `typeList` and `type`.
 * @param {number} data.images - the images of the project a person can label (not those kept to measure).
 * @param {number} data.references - the images kept to measure: they carry a label too, in the type worked on.
 * @param {Array<{id: string, available: boolean}>} data.catalogue - every type the application knows.
 * @param {Function} data.onAdd - called with a type id to add it to the project.
 * @param {Function} data.onChange - called with a type id to open Change type for it.
 */
export function drawTypes(host, { project, images, references = 0, catalogue, onAdd, onChange }) {
  const counts = { images };  // `images`: the images a person can label
  const own = new Set(project.typeList.map((item) => item.id));
  const rows = project.typeList.map((item) => typeRow(item, { ...counts, kept: item.id === project.type ? references : 0 }, onChange));
  const addable = catalogue.filter((item) => item.available && !own.has(item.id));
  const offers = addable.map((item) =>
    el(
      "li",
      { class: "type-offer" },
      el("span", { class: "type-offer-name", text: t(`ui.type.${item.id}.chip`) }),
      el("span", { class: "muted type-offer-hint", text: t(`ui.type.${item.id}.hint`) }),
      el("button", { type: "button", class: "btn btn-secondary btn-sm", onclick: (event) => addOnce(event.currentTarget, () => onAdd(item.id)) }, icon("plus"), t("ui.project.types.add")),
    ),
  );
  host.hidden = false;
  host.replaceChildren(
    el("div", { class: "section-head" }, el("h2", { class: "section-title", text: t("ui.project.types.title") })),
    el("h3", { class: "types-subtitle", text: t("ui.project.types.own") }),
    el(
      "div",
      { class: "table-frame table-scroll" },
      el(
        "table",
        { class: "table", "aria-label": t("ui.project.types.own") },
        tableHead([
          { text: t("ui.projects.col.type") },
          { text: t("ui.projects.col.classes"), num: true },
          { text: t("ui.projects.col.labeled"), num: true },
          { text: t("ui.project.col.progress") },
          { text: t("ui.projects.col.actions"), hidden: true },
        ]),
        el("tbody", {}, ...rows),
      ),
    ),
    ...(offers.length === 0
      ? []
      : [
          el("h3", { class: "types-subtitle", id: "types-can-add", text: t("ui.project.types.can_add") }),
          el("p", { class: "muted types-note", text: t("ui.project.types.can_add_hint") }),
          el("ul", { class: "type-offers", "aria-labelledby": "types-can-add" }, ...offers),
        ]),
  );
}

/**
 * Add a type to a project and tell the page.
 * @param {string} projectId - the project.
 * @param {string} type - the type id.
 * @param {Function} onTypeAdded - called when the type was added.
 */
export async function addType(projectId, type, onTypeAdded) {
  try {
    await api(`/api/projects/${projectId}/types`, { method: "POST", body: { type }, quiet: true });
    onTypeAdded();
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    if (error.code === "type_exists") {
      onTypeAdded();  // another click or tab already added it: the page only has to show it
      return;
    }
    showToast(errorText(error), { kind: "error" });
  }
}
