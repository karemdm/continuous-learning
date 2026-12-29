/**
 * The Trash of the Data page: the images moved to the trash of the project, a page at a time with Previous and Next,
 * with what the person can do with the ticked ones (restore, delete for good). "Select all" ticks the images of the
 * page; when the trash holds more, "Select all N in the trash" ticks every one of them, so restoring or deleting acts
 * on the whole trash without reading it. A trashed image keeps its labels and suggestions until it is deleted for
 * good. The server refuses every change while a job uses the project.
 * @module components/data/data-trash
 */

import { ApiError, api, errorText } from "../../shell/api.js";
import { chosenCount, isChosen } from "../../shell/choice.js";
import { openDialog } from "../../shell/dialog.js";
import { clear, el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { createPager } from "../../shell/pager.js";
import { showToast } from "../../shell/toast.js";

/** The images of a page of the trash. */
const TRASH_PAGE = 100;

/**
 * Open the Trash dialog.
 * @param {Object} s - the state of the Data page.
 * @param {Function} onChanged - called after images came back, so the page reads its lists again.
 * @returns {Promise<void>} resolves when the dialog is open.
 */
export async function openTrash(s, onChanged) {
  const view = { project: s.project, onChanged, chosen: new Set(), every: false, items: [], total: 0, offset: 0 };
  view.list = el("ul", { class: "trash-grid", "data-trash-list": "" });
  view.summary = el("p", { class: "muted", role: "status" });
  view.failure = el("p", { class: "field-error", role: "alert" });
  view.all = el("input", { type: "checkbox", class: "trash-all-box" });
  view.all.addEventListener("change", () => chooseAll(view, view.all.checked));
  view.everyButton = el("button", { type: "button", class: "btn btn-link", hidden: true, onclick: () => chooseEvery(view) });
  view.allRow = el("div", { class: "trash-all-row", hidden: true }, el("label", { class: "trash-all" }, view.all, el("span", { text: t("ui.data.trash.select_all") })), view.everyButton);
  view.pager = createPager({ labelKey: "ui.data.trash.pages", onStep: (step) => turn(view, step) });
  view.body = el("div", { class: "form" }, el("p", { class: "muted", text: t("ui.data.trash.help") }), view.summary, view.allRow, view.list, view.pager.element, view.failure);
  showTrash(view);
  await read(view);
}

/**
 * Show the Trash buttons (the one of the toolbar and the one of the empty state) only while the trash of the project
 * holds images, as the Projects page does with its own; a failed read hides them. The last read wins. The one of
 * the empty state counts the images, so a project whose images all went to the trash does not look new.
 * @param {Object} s - the state of the Data page.
 * @returns {Promise<void>} resolves when the buttons are up to date.
 */
export async function paintTrash(s) {
  s.trashTurn = (s.trashTurn ?? 0) + 1;
  const turn = s.trashTurn;
  let count = 0;
  try {
    count = (await api(`/api/projects/${s.project.id}/images/trash?limit=1`, { quiet: true })).total;
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
  }
  if (turn === s.trashTurn && !s.signal.aborted) {
    s.q("#data-trash").hidden = count === 0;
    const empty = s.q("#data-empty-trash");
    empty.hidden = count === 0;
    empty.textContent = t("ui.data.trash.open_count", { count, shown: formatNumber(count) });  // the empty page says why
  }
}

/**
 * Show the dialog of the trash (again, after the confirmation closed it).
 * @param {Object} view - the state of the dialog.
 */
function showTrash(view) {
  if (view.emptied) {
    return;
  }
  view.dialog = openDialog({
    title: t("ui.data.trash.title"),
    body: view.body,
    actions: [
      { label: t("ui.data.trash.delete"), kind: "danger", onClick: () => confirmDelete(view) },
      { label: t("ui.data.trash.restore"), kind: "primary", onClick: () => change(view, "restore", choiceBody(view), "ui.data.trash.restored", true) },
    ],
  });
  paintButtons(view);
}

/**
 * Enable "Delete selected for good" and "Restore selected" only while an image is ticked, and hide them while the
 * trash is empty (there is nothing to act on).
 * @param {Object} view - the state of the dialog.
 */
function paintButtons(view) {
  for (const button of view.dialog?.element.querySelectorAll(".dialog-foot .btn-danger, .dialog-foot .btn-primary") ?? []) {
    button.hidden = view.total === 0;
    button.disabled = chosenCount(view, view.total) === 0;
  }
}

/**
 * Ask before deleting for good: say how many images go and that it cannot be undone. Cancel has the focus. The
 * dialog of the trash comes back when this one closes, with the ticks kept.
 * @param {Object} view - the state of the dialog.
 * @returns {boolean} false: the dialog of the trash stays as it is until the confirmation opens.
 */
function confirmDelete(view) {
  view.failure.textContent = "";
  if (chosenCount(view, view.total) === 0) {
    view.failure.textContent = t("ui.data.trash.choose");
    return false;
  }
  const body = choiceBody(view);
  const count = body.ids ? body.ids.length : view.total;
  const text = el("div", {}, el("p", { text: t("ui.data.trash.confirm.what", { count }) }), el("p", { class: "muted", text: t("ui.trash.confirm.final") }));
  const dialog = openDialog({
    title: t("ui.data.trash.confirm.title", { count }),
    body: text,
    onClose: () => showTrash(view),
    actions: [{ label: t("ui.trash.delete"), kind: "danger", onClick: () => change(view, "empty", body, "ui.data.trash.emptied").then(() => undefined) }],
  });
  dialog.element.querySelector(".dialog-foot button")?.focus();
  return false;
}

/**
 * Read the page of the trash shown and draw it (the page before when this one is now empty).
 * @param {Object} view - the state of the dialog.
 * @returns {Promise<void>} resolves when drawn.
 */
async function read(view) {
  try {
    let answer = await api(`/api/projects/${view.project.id}/images/trash?offset=${view.offset}&limit=${TRASH_PAGE}`, { quiet: true });
    if (answer.items.length === 0 && view.offset > 0) {
      view.offset = Math.max(0, Math.floor((answer.total - 1) / TRASH_PAGE) * TRASH_PAGE);
      answer = await api(`/api/projects/${view.project.id}/images/trash?offset=${view.offset}&limit=${TRASH_PAGE}`, { quiet: true });
    }
    view.items = answer.items;
    view.total = answer.total;
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    view.failure.textContent = errorText(error);
    return;
  }
  draw(view);
}

/**
 * Show the previous or the next page (the ticks stay).
 * @param {Object} view - the state of the dialog.
 * @param {number} step - -1 or 1.
 * @returns {Promise<void>} resolves when drawn.
 */
function turn(view, step) {
  view.offset = Math.max(0, view.offset + step * TRASH_PAGE);
  return read(view);
}

/**
 * Tick every image of the page shown, or none.
 * @param {Object} view - the state of the dialog.
 * @param {boolean} on - true to tick them all.
 */
function chooseAll(view, on) {
  view.every = false;
  for (const item of view.items) {
    view.chosen[on ? "add" : "delete"](item.id);
  }
  draw(view);
}

/**
 * Tick every image of the trash, the pages not shown included.
 * @param {Object} view - the state of the dialog.
 */
function chooseEvery(view) {
  view.every = true;
  draw(view);
}

/**
 * Tick or untick one image, and paint the count and "Select all" again; unticking one while the whole trash is
 * chosen keeps the other images of the page ticked.
 * @param {Object} view - the state of the dialog.
 * @param {string} id - the image.
 * @param {boolean} on - true to tick it.
 */
function chooseOne(view, id, on) {
  if (view.every && !on) {
    view.every = false;
    view.chosen = new Set(view.items.map((item) => item.id));
  }
  view.chosen[on ? "add" : "delete"](id);
  paintChoice(view);
}

/**
 * Give the ids of a change: the ticked ids, or nothing (the whole trash) when every image of it is ticked, so the
 * images of the pages not shown go too.
 * @param {Object} view - the state of the dialog.
 * @returns {{ids?: string[]}} the JSON body of `images/trash/restore` and `images/trash/empty`.
 */
function choiceBody(view) {
  return view.every || (view.total > 0 && view.chosen.size === view.total) ? {} : { ids: [...view.chosen] };
}

/**
 * Write the summary line (how many images, how many ticked), the state of "Select all" and the offer to tick the
 * whole trash when it holds more than the page.
 * @param {Object} view - the state of the dialog.
 */
function paintChoice(view) {
  const count = view.total === 0 ? t("ui.data.trash.none") : t("ui.data.trash.count", { count: view.total });
  const chosen = chosenCount(view, view.total);
  const picked = chosen === 0 ? "" : ` ${t("ui.data.trash.selected", { count: chosen })}`;
  view.summary.textContent = count + picked;
  const ticked = view.items.filter((item) => isChosen(view, item.id)).length;
  view.allRow.hidden = view.items.length === 0;
  view.all.checked = view.items.length > 0 && ticked === view.items.length;
  view.all.indeterminate = ticked > 0 && ticked < view.items.length;
  view.everyButton.textContent = t("ui.data.trash.select_every", { count: view.total });
  view.everyButton.hidden = view.every || !view.all.checked || view.total <= view.items.length;
  view.pager.paint(view.offset, view.items.length, view.total);
  paintButtons(view);
  window.setTimeout(() => paintButtons(view), 0);  // after the dialog gave the button back its state
}

/**
 * Draw the grid, the summary line and "Select all".
 * @param {Object} view - the state of the dialog.
 */
function draw(view) {
  clear(view.list);
  for (const item of view.items) {
    const box = el("input", { type: "checkbox", checked: isChosen(view, item.id), "aria-label": item.name });
    box.addEventListener("change", () => chooseOne(view, item.id, box.checked));
    view.list.append(el("li", { class: "trash-item" }, el("label", {}, box, el("img", { src: `/api/images/${item.id}/thumb`, alt: "", loading: "lazy", decoding: "async" }), el("span", { class: "trash-name", text: item.name }))));
  }
  paintChoice(view);
}

/**
 * Restore or delete images of the trash, then read it again.
 * @param {Object} view - the state of the dialog.
 * @param {string} action - `restore` or `empty` (the routes under `images/trash`).
 * @param {Object} body - the JSON body.
 * @param {string} doneKey - the toast text key (it counts the images).
 * @param {boolean} [needsChoice] - whether images must be ticked first.
 * @returns {Promise<boolean>} always false: the dialog stays open and shows the new state.
 */
async function change(view, action, body, doneKey, needsChoice = false) {
  view.failure.textContent = "";
  if (needsChoice && chosenCount(view, view.total) === 0) {
    view.failure.textContent = t("ui.data.trash.choose");
    return false;
  }
  try {
    const answer = await api(`/api/projects/${view.project.id}/images/trash/${action}`, { method: "POST", body, quiet: true });
    showToast(t(doneKey, { count: answer.ids.length }), { kind: "ok" });
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    view.failure.textContent = errorText(error);
    return false;
  }
  view.chosen.clear();
  view.every = false;
  await read(view);
  view.onChanged();
  if (view.total === 0) {  // nothing is left to act on: the toast said what happened
    view.emptied = true;
    view.dialog.close();
  }
  return false;
}
