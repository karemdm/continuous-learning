/**
 * The classes panel of the project page: add a class (name and colour), rename it in place, recolour it, describe it,
 * reorder it by dragging (`class-drag.js`) or with the up and down buttons, and delete it after a confirmation.
 * Every change is one API call; the panel draws what the API answered, and a refused change is explained next
 * to where the person was working (or in a toast when it belongs to the whole project, like `project_busy`).
 * @module components/class-panel
 */

import { ApiError, api, codeText, errorText, report } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { nameProblem } from "../shell/field-rules.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { requestFilter } from "../shell/image-filter.js";
import { sectionHref, setCurrentProject } from "../shell/current-project.js";
import { ANOMALY, BOX_TYPES, CLASSIFICATION, SHAPE_TYPES, typePath } from "../shell/types.js";
import { shownClass } from "./class-chip.js";
import { describeClass } from "./class-describe.js";
import { listenToDrag } from "./class-drag.js";
import { chooseClassToMoveTo, moveWords } from "./class-move.js";
import { classRow } from "./class-row.js";
import { renameManyDialog } from "./class-rename-many.js";
import { chooseColor } from "./color-dialog.js";

/** Codes of the API that belong to the name field of a class. */
const NAME_CODES = ["name_empty", "name_taken", "name_too_long"];

/**
 * Give the key of the sentence that opens the classes of a type: the kinds of object to find for boxes and regions,
 * the classes an image may have several of, or none (multi-label), and what to tell apart (with a "normal" or
 * "other" class) for the rest.
 * @param {{type: string, typeList?: Array<{id: string, multi_label?: boolean}>}} project - the project, with the
 *   annotation type shown and its types (see `withTypes`).
 * @returns {string} the text key.
 */
function introKey({ type, typeList = [] }) {
  if (SHAPE_TYPES.has(type)) {
    return "ui.project.classes.intro_shapes";
  }
  if (type === ANOMALY) {
    return "ui.project.classes.intro_anomaly";
  }
  if (type === CLASSIFICATION && typeList.find((item) => item.id === type)?.multi_label) {
    return "ui.project.classes.intro_multi";
  }
  return BOX_TYPES.has(type) ? "ui.project.classes.intro_boxes" : "ui.project.classes.intro";
}

/** The default `onChange`: nothing depends on the classes. */
function ignoreChange() {}

/**
 * Build the panel and keep it up to date.
 * @param {HTMLElement} root - the element to fill (it is emptied first).
 * @param {{id: string, type: string, classes: Array<{id: string, name: string, color: string}>}} project - the project, with
 *   the annotation type shown and its classes (see `withTypes`).
 * @param {Function} [onChange] - called with the list of classes after each change (not on the first draw), for
 *   the page to redraw what depends on it.
 */
export function mountClassPanel(root, project, onChange = ignoreChange) {
  const s = createState(project, onChange);
  s.nameInput.addEventListener("input", () => clearNameError(s));
  listenToDrag(s, (order, keep) => reorder(s, order, keep));
  paintColorButton(s);
  root.replaceChildren(
    el("div", { class: "section-head" }, el("h2", { class: "section-title", text: t("ui.project.classes.title") }), s.count, s.renameMany),
    el("p", { class: "muted prose", text: t(introKey(project)) }),
    buildForm(s),
    s.empty,
    s.next,
    el("div", { class: "class-table" }, buildListHead(), s.list),
    s.counted,
    s.live,
  );
  draw(s);
  readCounts(s);
}

/**
 * Make the state of the panel and its elements.
 * @param {{id: string, type: string, classes: Object[]}} project - the project.
 * @param {Function} onChange - called with the list of classes after each change.
 * @returns {Object} the state: `pendingColor` is the colour of the next class (null: the next of the palette),
 *   `highlight` the id of a class just added, `adding` the queue of classes being saved one at a time, `dragged`
 *   the row being dragged and `counts` the images per class id (null while unknown).
 */
function createState(project, onChange) {
  const s = { project, onChange, base: `${typePath(project.id, project.type)}/classes`, classes: [...project.classes] };
  Object.assign(s, { pendingColor: null, highlight: null, adding: Promise.resolve(), dragged: null, counts: null, images: null });
  s.handlers = {
    rename: (item, name) => rename(s, item, name),
    recolor: (item) => recolor(s, item),
    describe: (item) => describeClass(s.base, item, (saved) => replaceClass(s, saved)),
    move: (item, delta) => move(s, item, delta),
    remove: (item) => remove(s, item),
  };
  s.live = el("p", { class: "sr-only", role: "status", "aria-live": "polite" });
  s.list = el("ul", { class: "class-list", "aria-label": t("ui.project.classes.title") });
  s.empty = el("p", { class: "muted class-empty", text: t("ui.project.classes.none") });
  s.count = el("span", { class: "count", "aria-live": "polite" });
  s.renameMany = el("button", { type: "button", class: "btn btn-secondary btn-sm section-head-end", hidden: true, text: t("ui.class.rename_many.button"), onclick: () => renameManyDialog(s, (saved) => replaceClass(s, saved)) });
  const importHref = sectionHref("data", null, null, { import: "folder" });
  s.next = el("p", { class: "class-next", hidden: true }, el("a", { class: "btn btn-link", href: importHref, text: t("ui.class.next_images") }));
  s.counted = el("p", { class: "muted", hidden: true });  // says that the images kept to measure are not in the column
  s.nameInput = el("input", { id: "class-name", class: "input", type: "text", autocomplete: "off", "aria-describedby": "class-name-error" });
  s.nameError = el("p", { id: "class-name-error", class: "field-error", role: "alert" });
  s.colorButton = el("button", { type: "button", class: "btn btn-secondary class-color-pick", onclick: () => pickNewColor(s) });
  return s;
}

/**
 * Build the form that adds a class.
 * @param {Object} s - the state of the panel.
 * @returns {HTMLElement} the form.
 */
function buildForm(s) {
  return el(
    "form",
    { class: "class-add", novalidate: true, onsubmit: (event) => add(s, event) },
    el(
      "div",
      { class: "field class-add-name" },
      el("label", { class: "field-label", for: "class-name", text: t("ui.class.name_label") }),
      s.nameInput,
      s.nameError,
    ),
    el("div", { class: "field" }, el("span", { class: "field-label", text: t("ui.class.color_label") }), s.colorButton),
    el("button", { type: "submit", class: "btn btn-primary class-add-button" }, icon("plus"), t("ui.class.add")),
  );
}

/**
 * Build the head of the list of classes.
 * @returns {HTMLElement} the head.
 */
function buildListHead() {
  return el(
    "div",
    { class: "class-list-head", "aria-hidden": "true" },
    el("span", { class: "class-list-head-name", text: t("ui.project.col.class") }),
    el("span", { class: "class-images", text: t("ui.class.col.images") }),
  );
}

/**
 * Read the images per class once the panel is shown (a help: without them the column shows a dash).
 * @param {Object} s - the state of the panel.
 */
function readCounts(s) {
  api(`${typePath(s.project.id, s.project.type)}/labels/summary`, { quiet: true })
    .then((summary) => {
      s.counts = summary.per_class;
      s.images = summary.total_images ?? null;
      const kept = summary.reference?.total ?? 0;
      s.counted.hidden = kept === 0;
      s.counted.textContent = t("ui.project.classes.counted", { reference: formatNumber(kept), total: formatNumber(summary.total_images ?? 0) });
      draw(s);
    })
    .catch(() => {});
}

/**
 * Clear the refusal of the name field.
 * @param {Object} s - the state of the panel.
 */
function clearNameError(s) {
  s.nameError.textContent = "";
  s.nameInput.removeAttribute("aria-invalid");
}

/**
 * Show the colour that the next class will get on its button as a swatch alone (the field label names it); the
 * name of the button says the colour once one is chosen.
 * @param {Object} s - the state of the panel.
 */
function paintColorButton(s) {
  const label = s.pendingColor === null ? t("ui.class.color_label") : t("ui.class.color_button", { color: s.pendingColor });
  s.colorButton.setAttribute("aria-label", label);  // the swatch alone: the field label above already says Color
  s.colorButton.title = label;
  s.colorButton.replaceChildren(el("span", { class: s.pendingColor === null ? "class-swatch class-swatch-auto" : "class-swatch", style: `--c: ${s.pendingColor ?? "transparent"}`, "aria-hidden": "true" }));
}

/**
 * Let the person choose the colour of the class about to be added.
 * @param {Object} s - the state of the panel.
 */
async function pickNewColor(s) {
  const color = await chooseColor({ title: t("ui.class.color_new_title"), confirm: t("ui.color.use"), current: s.pendingColor });
  if (color !== null) {
    s.pendingColor = color;
    paintColorButton(s);
    if (s.nameInput.value.trim() === "") {
      s.nameInput.focus();  // the next thing to do; with a name typed, or when cancelled, focus stays on the colour button
    }
  }
}

/**
 * Draw the list from `classes`.
 * @param {Object} s - the state of the panel.
 * @param {{focus?: string, move?: string}} [keep] - the button to focus again after the redraw: the id of a
 *   class and the kind of button ("up" or "down").
 */
function draw(s, keep = {}) {
  const { classes, counts } = s;
  const handlers = { ...s.handlers, firstReserved: classes[0]?.reserved === true };
  s.list.replaceChildren(...classes.map((item, index) => classRow(item, index, classes.length, counts === null ? null : (counts[item.id] ?? 0), handlers)));
  s.empty.hidden = classes.length > 0;
  s.next.hidden = classes.length === 0 || s.images !== 0;  // the classes are there and no image is: the next step
  s.list.closest(".class-table").hidden = classes.length === 0;
  s.renameMany.hidden = classes.filter((item) => !item.reserved).length < 2;  // one class is renamed in its row
  s.count.textContent = formatNumber(classes.length);
  s.count.title = t("ui.project.classes.count", { count: classes.length });
  if (s.highlight) {
    const row = s.list.querySelector(`[data-class="${s.highlight}"]`);
    row?.classList.add("is-new");
    row?.scrollIntoView({ block: "nearest" });
    s.highlight = null;
  }
  if (keep.focus) {
    const row = s.list.querySelector(`[data-class="${keep.focus}"]`);
    const wanted = row?.querySelector(`[data-move="${keep.move}"]`);
    (wanted && !wanted.disabled ? wanted : row?.querySelector(".class-actions .btn:not(:disabled)"))?.focus();
  }
}

/**
 * Draw the list after the classes changed and tell the page, which redraws what depends on them.
 * @param {Object} s - the state of the panel.
 * @param {{focus?: string, move?: string}} [keep] - the button to focus again (see `draw`).
 */
function drawChanged(s, keep = {}) {
  draw(s, keep);
  s.onChange(s.classes);
}

/**
 * Put a class saved by the API in place of the old one and draw the list.
 * @param {Object} s - the state of the panel.
 * @param {{id: string}} saved - the class as saved.
 */
function replaceClass(s, saved) {
  s.classes = s.classes.map((entry) => (entry.id === saved.id ? saved : entry));
  drawChanged(s);
}

/**
 * Save a new name.
 * @param {Object} s - the state of the panel.
 * @param {{id: string}} item - the class.
 * @param {string} name - the name typed.
 * @returns {Promise<string|null>} null when saved, else the text of the refusal for the field.
 */
async function rename(s, item, name) {
  try {
    const saved = await api(`${s.base}/${item.id}`, { method: "PATCH", quiet: true, body: { name } });
    replaceClass(s, saved);
    s.live.textContent = t("ui.class.renamed", { name: saved.name });
    return null;
  } catch (error) {
    if (error instanceof ApiError && NAME_CODES.includes(error.code)) {
      return errorText(error);
    }
    report(error);
    return errorText(error);
  }
}

/**
 * Choose and save another colour.
 * @param {Object} s - the state of the panel.
 * @param {{id: string, name: string, color: string}} item - the class.
 */
async function recolor(s, item) {
  const color = await chooseColor({ title: t("ui.class.color_title", { name: item.name }), confirm: t("ui.color.save"), current: item.color });
  if (color === null || color === item.color) {
    return;
  }
  try {
    const saved = shownClass(await api(`${s.base}/${item.id}`, { method: "PATCH", quiet: true, body: { color } }));
    replaceClass(s, saved);
    s.live.textContent = t("ui.class.recolored", { name: saved.name, color: saved.color });
  } catch (error) {
    report(error);
  }
}

/**
 * Save a new order and draw what the API answered (or the old order when it refuses).
 * @param {Object} s - the state of the panel.
 * @param {string[]} order - every class id once.
 * @param {{focus?: string, move?: string}} [keep] - the button to focus again.
 * @returns {Promise<boolean>} true when the order was saved.
 */
async function reorder(s, order, keep = {}) {
  try {
    s.classes = (await api(`${s.base}/order`, { method: "PUT", quiet: true, body: { order } })).map(shownClass);
    drawChanged(s, keep);
    return true;
  } catch (error) {
    draw(s, keep);
    report(error);
    return false;
  }
}

/**
 * Move a class one place.
 * @param {Object} s - the state of the panel.
 * @param {{id: string, name: string}} item - the class.
 * @param {number} delta - -1 for up, 1 for down.
 */
async function move(s, item, delta) {
  const from = s.classes.findIndex((entry) => entry.id === item.id);
  const to = from + delta;
  if (to < 0 || to >= s.classes.length) {
    return;
  }
  const order = s.classes.map((entry) => entry.id);
  order.splice(to, 0, order.splice(from, 1)[0]);
  const saved = await reorder(s, order, { focus: item.id, move: delta < 0 ? "up" : "down" });
  if (saved) {
    s.live.textContent = t("ui.class.moved", { name: item.name, position: to + 1, total: s.classes.length });
  }
}

/**
 * Start deleting a class: say first how many images have it, because those must move to another class before
 * it can go; only a class nobody uses gets the confirmation.
 * @param {Object} s - the state of the panel.
 * @param {{id: string, name: string}} item - the class.
 */
async function remove(s, item) {
  let used_by = {};
  let kept_by = {};
  let objects_by = {};
  try {
    const summary = await api(`${typePath(s.project.id, s.project.type)}/labels/summary`, { quiet: true });
    used_by = summary.per_class;
    kept_by = summary.reference?.per_class ?? {};
    objects_by = summary.boxes_per_class ?? {};
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    // not known: the confirmation below still works, and the server refuses a class in use
  }
  const used = used_by[item.id] ?? 0;
  const kept = kept_by[item.id] ?? 0;
  if (used > 0) {
    const { objects } = moveWords(s.project.type);  // the list of classes then counts boxes or shapes too
    askToMove(s, item, { used, kept, objects: objects_by[item.id] ?? 0 }, objects ? objects_by : used_by);
  } else {
    confirmDelete(s, item, kept);
  }
}

/**
 * Open Data on the images of a class.
 * @param {Object} s - the state of the panel.
 * @param {{id: string}} item - the class.
 */
function showImages(s, item) {
  setCurrentProject(s.project);
  requestFilter(s.project.id, { kind: "class", classIds: [item.id] });
  window.location.hash = sectionHref("data");
}

/**
 * Explain that a class with images cannot be deleted yet and offer the two ways out: look at those images in
 * Data, or label them all with another class (no need to load them) and then delete.
 * @param {Object} s - the state of the panel.
 * @param {{id: string, name: string}} item - the class.
 * @param {{used: number, kept: number, objects: number}} counts_of - how many images teach with it, how many are kept
 *   to measure and, in a type of objects, how many boxes or shapes have it.
 * @param {Object<string, number>} counts - images (in a type of objects, boxes or shapes) per class id, shown in the
 *   list of classes to move to.
 */
function askToMove(s, item, { used, kept, objects }, counts) {
  const { project, classes } = s;
  const words = moveWords(project.type);  // a type of objects counts and moves its boxes or shapes
  const count = words.objects ? objects : used;
  const actions = [{ label: t("ui.class.in_use_show"), kind: "secondary", onClick: () => showImages(s, item) }];
  if (classes.length > 1) {
    actions.push({
      label: t(words.move, { count }),
      kind: "primary",
      onClick: () => chooseClassToMoveTo({ projectId: project.id, type: project.type, from: item, count, classes, counts, onDone: () => remove(s, item) }),
    });
  }
  openDialog({
    title: t("ui.class.in_use_title", { name: item.name }),
    body: el("div", { class: "form" }, el("p", { text: t(words.body, { name: item.name, count }) }), ...keptNote(item, kept)),
    actions,
  });
}

/**
 * Say how many images kept to measure have a class (their label goes with the class).
 * @param {{name: string}} item - the class.
 * @param {number} kept - how many images kept to measure have it.
 * @returns {HTMLElement[]} the note, or nothing when no image kept to measure has the class.
 */
function keptNote(item, kept) {
  return kept > 0 ? [el("p", { text: t("ui.class.delete_kept", { name: item.name, count: kept }) })] : [];
}

/**
 * Delete a class that no image has (the button of the confirmation).
 * @param {Object} s - the state of the panel.
 * @param {{id: string, name: string}} item - the class.
 * @param {{problem: HTMLElement, deleted: boolean}} dialog - the error line of the dialog and whether it was deleted.
 * @returns {Promise<boolean|undefined>} false to keep the dialog open on a refusal.
 */
async function deleteClass(s, item, dialog) {
  try {
    await api(`${s.base}/${item.id}`, { method: "DELETE", quiet: true });
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    dialog.problem.textContent = errorText(error);
    return false;
  }
  dialog.deleted = true;
  s.classes = s.classes.filter((entry) => entry.id !== item.id);
  drawChanged(s);
  s.live.textContent = t("ui.class.deleted", { name: item.name });
  return undefined;
}

/**
 * Ask before deleting a class that no image has.
 * @param {Object} s - the state of the panel.
 * @param {{id: string, name: string}} item - the class.
 * @param {number} [kept] - how many images kept to measure have it (their label goes with the class).
 */
function confirmDelete(s, item, kept = 0) {
  const dialog = { problem: el("p", { class: "field-error", role: "alert" }), deleted: false };
  openDialog({
    title: t("ui.class.delete_title", { name: item.name }),
    body: el("div", { class: "form" }, el("p", { text: t("ui.class.delete_body", { name: item.name }) }), ...keptNote(item, kept), dialog.problem),
    onClose: () => dialog.deleted && s.nameInput.focus(),  // the button that opened the dialog is gone: continue at the add form
    actions: [{ label: t("ui.class.delete_confirm"), kind: "danger", onClick: () => deleteClass(s, item, dialog) }],
  });
}

/**
 * Say under the name field why a name was refused.
 * @param {Object} s - the state of the panel.
 * @param {string} text - the reason.
 */
function refuseName(s, text) {
  s.nameError.textContent = text;
  s.nameInput.setAttribute("aria-invalid", "true");
}

/**
 * Add the class typed in the form; a name the server would refuse (empty or too long) is refused here.
 * @param {Object} s - the state of the panel.
 * @param {SubmitEvent} event - the submit of the form.
 */
function add(s, event) {
  event.preventDefault();
  const problem = nameProblem(s.nameInput.value);
  if (problem) {
    refuseName(s, codeText(problem.code, problem.params));
    s.nameInput.focus();
    return;
  }
  // The field is emptied at once, so a fast typist starts the next name on a clean field; the names wait in a
  // queue and are saved one after the other, in the order they were typed.
  const name = s.nameInput.value;
  const color = s.pendingColor;
  s.nameInput.value = "";
  s.pendingColor = null;
  paintColorButton(s);
  clearNameError(s);
  s.adding = s.adding.then(() => save(s, name, color));
}

/**
 * Save one new class and show it, or show why it was refused.
 * @param {Object} s - the state of the panel.
 * @param {string} name - the name as typed.
 * @param {string|null} color - the chosen colour, or null for the next palette colour.
 * @returns {Promise<void>} resolves when the answer is shown.
 */
async function save(s, name, color) {
  try {
    const created = await api(s.base, { method: "POST", quiet: true, body: { name, color } });
    s.classes = [...s.classes, created];
    s.counts = s.counts === null ? null : { ...s.counts, [created.id]: 0 };
    s.highlight = created.id;
    drawChanged(s);
    s.live.textContent = t("ui.class.added", { name: created.name });
  } catch (error) {
    if (!s.nameInput.value) s.nameInput.value = name; // give the refused name back to fix it
    if (error instanceof ApiError && NAME_CODES.includes(error.code)) {
      refuseName(s, errorText(error));
    } else if (error instanceof ApiError && error.code === "invalid_color") {
      s.nameError.textContent = errorText(error);
    } else {
      report(error);
    }
  }
  s.nameInput.focus();
}
