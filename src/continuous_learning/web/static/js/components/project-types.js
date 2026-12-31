/**
 * Settings: the annotation types of the project with their classes and labeled images, Change type for each (and
 * one class or several per image for classification), and the types that can still be added. The head row of the small tables of the project pages is here too.
 * @module components/project-types
 */

import { ApiError, api, codeText, errorText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { labelableImages, labeledShort, labeledSummary } from "../shell/progress.js";
import { showToast } from "../shell/toast.js";
import { CLASSIFICATION } from "../shell/types.js";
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
 * Build the choice of the classification type between one class per image and several. Like Change type, it can
 * change only while the type holds no work.
 * @param {Object} item - the classification type of the project, with `multi_label` and `changeable`.
 * @param {Function} onMultiLabel - called with the new choice.
 * @returns {HTMLElement} the check box with its text and, while it cannot change, the reason under it.
 */
function multiLabelCheck(item, onMultiLabel) {
  const locked = item.changeable === false;
  const input = el("input", {
    type: "checkbox",
    class: "type-multi-input",
    checked: item.multi_label === true,
    disabled: locked,
    onchange: (event) => onMultiLabel(event.currentTarget.checked),
  });
  const check = el("label", { class: "check type-multi" }, input, el("span", { text: t("ui.project.multi_label.label") }));
  return el("div", {}, check, locked ? el("p", { class: "muted type-multi-locked", text: t("ui.project.multi_label.locked") }) : null);
}

/**
 * Build the row of one annotation type: its classes, the images labeled in it and Change type (only for a type
 * that holds no work: another one cannot take the place of a type with labels, suggestions or versions). The
 * classification type also shows whether an image can have several classes.
 * @param {Object} item - the type of the project, with its `classes`, `labeled` and `references` (its images kept to
 *   measure: they belong to this type only and are not work to label).
 * @param {number} images - every image of the project.
 * @param {Object} hooks - `onChange` (called with a type id to open Change type for it) and `onMultiLabel` (called
 *   with the new choice of the classification type).
 * @returns {HTMLElement} the `<tr>`.
 */
function typeRow(item, images, { onChange, onMultiLabel }) {
  const name = t(`ui.type.${item.id}.chip`);
  const kept = item.references ?? 0;
  return el(
    "tr",
    {},
    el("th", { scope: "row" }, el("span", { text: name }), item.id === CLASSIFICATION ? multiLabelCheck(item, onMultiLabel) : null),
    el("td", { class: "num", "data-label": t("ui.projects.col.classes"), text: formatNumber(item.classes.length) }),
    el("td", { class: "num", "data-label": t("ui.projects.col.labeled"), title: labeledSummary(images, item.labeled, kept), text: labeledShort(images, item.labeled, kept) }),
    el("td", { "data-label": t("ui.project.col.progress") }, progressBar(item.labeled, labelableImages(images, kept), name)),
    item.changeable === false ? lockedCell(item.id, name) : el(
      "td",
      { class: "col-actions" },
      el("button", { type: "button", class: "btn btn-secondary btn-sm type-change", "aria-label": t("ui.project.change_type.named", { type: name }), onclick: () => onChange(item.id) }, icon("sliders"), t("ui.project.menu.change_type")),
    ),
  );
}

/**
 * Build the action cell of a type that cannot change: the same Change type button as the other rows, off, with the
 * reason as its tooltip and read with it.
 * @param {string} id - the type id.
 * @param {string} name - the name of the type.
 * @returns {HTMLElement} the `<td>`.
 */
function lockedCell(id, name) {
  const why = codeText("type_not_empty", { type: name });
  const reasonId = `type-locked-${id}`;
  return el(
    "td",
    { class: "col-actions" },
    el("button", { type: "button", class: "btn btn-secondary btn-sm type-locked", disabled: true, title: why, "aria-describedby": reasonId }, icon("sliders"), t("ui.project.menu.change_type")),
    el("span", { id: reasonId, class: "sr-only", text: why }),
  );
}

/**
 * Draw the annotation types of the project and the ones that can be added.
 * @param {HTMLElement} host - the element to fill.
 * @param {Object} data - what the section needs.
 * @param {Object} data.project - the project with its `typeList` and `type`.
 * @param {number} data.images - every image of the project; each type leaves out its own images kept to measure.
 * @param {Array<{id: string}>} data.catalogue - every type the application knows; each can be added.
 * @param {Function} data.onAdd - called with a type id to add it to the project.
 * @param {Function} data.onChange - called with a type id to open Change type for it.
 * @param {Function} data.onMultiLabel - called with the new choice of the classification type (several classes per
 *   image or one).
 */
export function drawTypes(host, { project, images, catalogue, onAdd, onChange, onMultiLabel }) {
  const own = new Set(project.typeList.map((item) => item.id));
  const rows = project.typeList.map((item) => typeRow(item, images, { onChange, onMultiLabel }));
  const addable = catalogue.filter((item) => !own.has(item.id));
  const offers = addable.map((item) =>
    el(
      "li",
      { class: "type-offer" },
      el("span", { class: "type-offer-name", text: t(`ui.type.${item.id}.chip`) }),
      el("span", { class: "muted type-offer-hint", text: t(`ui.type.${item.id}.hint`) }),
      el(
        "button",
        {
          type: "button",
          class: "btn btn-secondary btn-sm",
          "aria-label": t("ui.project.types.add_named", { type: t(`ui.type.${item.id}.chip`) }),
          onclick: (event) => addOnce(event.currentTarget, () => onAdd(item.id)),
        },
        icon("plus"),
        t("ui.project.types.add"),
      ),
    ),
  );
  host.hidden = false;
  host.replaceChildren(
    el("div", { class: "section-head" }, el("h2", { class: "section-title", text: t("ui.project.types.title") })),
    el(
      "div",
      { class: "table-frame table-scroll" },
      el(
        "table",
        { class: "table types-table", "aria-label": t("ui.project.types.own") },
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

/**
 * Choose one class or several classes per image for the classification type and tell the page; a refusal (the
 * type got work in another tab) is shown and the page draws the type again as it is.
 * @param {string} projectId - the project.
 * @param {boolean} multiLabel - true for several classes per image.
 * @param {Function} onSaved - called after the answer (the page reads the project again).
 */
export async function saveMultiLabel(projectId, multiLabel, onSaved) {
  try {
    await api(`/api/projects/${projectId}/types/${CLASSIFICATION}`, { method: "PATCH", body: { multi_label: multiLabel }, quiet: true });
    showToast(t(multiLabel ? "ui.project.multi_label.on" : "ui.project.multi_label.off"));
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    showToast(errorText(error), { kind: "error" });
  }
  onSaved();
}
