/**
 * The classes panel of the project page: add a class (name and colour), rename it in place, recolour it,
 * reorder it by dragging or with the up and down buttons, and delete it after a confirmation.
 * Every change is one API call; the panel draws what the API answered, and a refused change is explained next
 * to where the person was working (or in a toast when it belongs to the whole project, like `project_busy`).
 * @module components/class-panel
 */

import { ApiError, api, errorText } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { showToast } from "../shell/toast.js";
import { requestFilter } from "../shell/image-filter.js";
import { sectionHref, setCurrentProject } from "../shell/current-project.js";
import { BOX_TYPES, SHAPE_TYPES, typePath } from "../shell/types.js";
import { chooseClassToMoveTo } from "./class-move.js";
import { classRow } from "./class-row.js";
import { chooseColor } from "./color-dialog.js";

/** Codes of the API that belong to the name field of a class. */
const NAME_CODES = ["name_empty", "name_taken", "name_too_long"];

/**
 * Show an error that belongs to the whole project (busy, not found, network) as a toast.
 * @param {Error} error - what was thrown.
 */
function reportError(error) {
  if (!(error instanceof ApiError)) {
    throw error;
  }
  showToast(errorText(error), { kind: "error" });
}

/**
 * Give the key of the sentence that opens the classes of a type: the kinds of object to find for boxes and regions,
 * and what to tell apart (with a "normal" or "other" class) for the rest.
 * @param {string} type - the annotation type.
 * @returns {string} the text key.
 */
function introKey(type) {
  if (SHAPE_TYPES.has(type)) {
    return "ui.project.classes.intro_shapes";
  }
  return BOX_TYPES.has(type) ? "ui.project.classes.intro_boxes" : "ui.project.classes.intro";
}

/**
 * Build the panel and keep it up to date.
 * @param {HTMLElement} root - the element to fill (it is emptied first).
 * @param {{id: string, type: string, classes: Array<{id: string, name: string, color: string}>}} project - the project, with
 *   the annotation type shown and its classes (see `withTypes`).
 * @param {Function} [onChange] - called with the list of classes after each change, for the page to redraw
 *   what depends on it.
 */
export function mountClassPanel(root, project, onChange = () => {}) {
  const base = `${typePath(project.id, project.type)}/classes`;
  let classes = [...project.classes];
  let pendingColor = null;
  let highlight = null;
  let adding = Promise.resolve(); // the queue of classes being saved, one at a time
  let dragged = null;
  let counts = null; // images per class id, read once the panel is shown (null while unknown)

  const live = el("p", { class: "sr-only", role: "status", "aria-live": "polite" });
  const list = el("ul", { class: "class-list", "aria-label": t("ui.project.classes.title") });
  const empty = el("p", { class: "muted class-empty", text: t("ui.project.classes.none") });
  const count = el("span", { class: "count", "aria-live": "polite" });
  const counted = el("p", { class: "muted", hidden: true });  // says that the images kept to measure are not in the column

  const nameInput = el("input", {
    id: "class-name",
    class: "input",
    type: "text",
    autocomplete: "off",
    "aria-describedby": "class-name-error",
  });
  const nameError = el("p", { id: "class-name-error", class: "field-error", role: "alert" });
  nameInput.addEventListener("input", () => {
    nameError.textContent = "";
    nameInput.removeAttribute("aria-invalid");
  });
  const colorButton = el("button", { type: "button", class: "btn btn-secondary class-color-pick", onclick: () => pickNewColor() });

  /** Show the colour that the next class will get on its button. */
  function paintColorButton() {
    const label = pendingColor === null ? t("ui.class.color_auto") : pendingColor;
    colorButton.replaceChildren(
      el("span", { class: pendingColor === null ? "class-swatch class-swatch-auto" : "class-swatch", style: `--c: ${pendingColor ?? "transparent"}`, "aria-hidden": "true" }),
      el("span", { text: t("ui.class.color_button", { color: label }) }),
    );
  }

  /** Let the person choose the colour of the class about to be added. */
  async function pickNewColor() {
    const color = await chooseColor({ title: t("ui.class.color_new_title"), confirm: t("ui.color.use"), current: pendingColor });
    if (color !== null) {
      pendingColor = color;
      paintColorButton();
    }
    nameInput.focus();
  }

  /**
   * Draw the list from `classes`.
   * @param {{focus?: string, move?: string}} [keep] - the button to focus again after the redraw: the id of a
   *   class and the kind of button ("up" or "down").
   */
  function draw(keep = {}) {
    const handlers = { rename, recolor, move, remove };
    list.replaceChildren(...classes.map((item, index) => classRow(item, index, classes.length, counts === null ? null : (counts[item.id] ?? 0), { ...handlers, firstReserved: classes[0]?.reserved === true })));
    empty.hidden = classes.length > 0;
    list.closest(".class-table").hidden = classes.length === 0;
    count.textContent = formatNumber(classes.length);
    count.title = t("ui.project.classes.count", { count: classes.length });
    if (highlight) {
      const row = list.querySelector(`[data-class="${highlight}"]`);
      row?.classList.add("is-new");
      row?.scrollIntoView({ block: "nearest" });
      highlight = null;
    }
    if (keep.focus) {
      const row = list.querySelector(`[data-class="${keep.focus}"]`);
      const wanted = row?.querySelector(`[data-move="${keep.move}"]`);
      (wanted && !wanted.disabled ? wanted : row?.querySelector(".class-actions .btn:not(:disabled)"))?.focus();
    }
    onChange(classes);
  }

  /**
   * Save a new name.
   * @param {{id: string}} item - the class.
   * @param {string} name - the name typed.
   * @returns {Promise<string|null>} null when saved, else the text of the refusal for the field.
   */
  async function rename(item, name) {
    try {
      const saved = await api(`${base}/${item.id}`, { method: "PATCH", quiet: true, body: { name } });
      classes = classes.map((entry) => (entry.id === item.id ? saved : entry));
      draw();
      live.textContent = t("ui.class.renamed", { name: saved.name });
      return null;
    } catch (error) {
      if (error instanceof ApiError && NAME_CODES.includes(error.code)) {
        return errorText(error);
      }
      reportError(error);
      return errorText(error);
    }
  }

  /**
   * Choose and save another colour.
   * @param {{id: string, name: string, color: string}} item - the class.
   */
  async function recolor(item) {
    const color = await chooseColor({ title: t("ui.class.color_title", { name: item.name }), confirm: t("ui.color.save"), current: item.color });
    if (color === null || color === item.color) {
      return;
    }
    try {
      const saved = await api(`${base}/${item.id}`, { method: "PATCH", quiet: true, body: { color } });
      classes = classes.map((entry) => (entry.id === item.id ? saved : entry));
      draw();
      live.textContent = t("ui.class.recolored", { name: saved.name, color: saved.color });
    } catch (error) {
      reportError(error);
    }
  }

  /**
   * Save a new order and draw what the API answered (or the old order when it refuses).
   * @param {string[]} order - every class id once.
   * @param {{focus?: string, move?: string}} [keep] - the button to focus again.
   * @returns {Promise<boolean>} true when the order was saved.
   */
  async function reorder(order, keep = {}) {
    try {
      classes = await api(`${base}/order`, { method: "PUT", quiet: true, body: { order } });
      draw(keep);
      return true;
    } catch (error) {
      draw(keep);
      reportError(error);
      return false;
    }
  }

  /**
   * Move a class one place.
   * @param {{id: string, name: string}} item - the class.
   * @param {number} delta - -1 for up, 1 for down.
   */
  async function move(item, delta) {
    const from = classes.findIndex((entry) => entry.id === item.id);
    const to = from + delta;
    if (to < 0 || to >= classes.length) {
      return;
    }
    const order = classes.map((entry) => entry.id);
    order.splice(to, 0, order.splice(from, 1)[0]);
    const saved = await reorder(order, { focus: item.id, move: delta < 0 ? "up" : "down" });
    if (saved) {
      live.textContent = t("ui.class.moved", { name: item.name, position: to + 1, total: classes.length });
    }
  }

  /**
   * Start deleting a class: say first how many images have it, because those must move to another class before
   * it can go; only a class nobody uses gets the confirmation.
   * @param {{id: string, name: string}} item - the class.
   */
  async function remove(item) {
    let used_by = {};
    try {
      ({ per_class: used_by } = await api(`${typePath(project.id, project.type)}/labels/summary`, { quiet: true }));
    } catch (error) {
      if (!(error instanceof ApiError)) {
        throw error;
      }
      // not known: the confirmation below still works, and the server refuses a class in use
    }
    const used = used_by[item.id] ?? 0;
    if (used > 0) {
      askToMove(item, used, used_by);
    } else {
      confirmDelete(item);
    }
  }

  /**
   * Explain that a class with images cannot be deleted yet and offer the two ways out: look at those images in
   * Data, or label them all with another class (no need to load them) and then delete.
   * @param {{id: string, name: string}} item - the class.
   * @param {number} used - how many images have it.
   * @param {Object<string, number>} counts - images per class id (shown in the list of classes to move to).
   */
  function askToMove(item, used, counts) {
    const actions = [
      {
        label: t("ui.class.in_use_show"),
        kind: "secondary",
        onClick: () => {
          setCurrentProject(project);
          requestFilter(project.id, { kind: "class", classIds: [item.id] });
          window.location.hash = sectionHref("data");
        },
      },
    ];
    if (classes.length > 1) {
      actions.unshift({
        label: t("ui.class.in_use_move", { count: used }),
        kind: "primary",
        onClick: () => chooseClassToMoveTo({ projectId: project.id, type: project.type, from: item, count: used, classes, counts, onDone: () => remove(item) }),
      });
    }
    openDialog({
      title: t("ui.class.in_use_title", { name: item.name }),
      body: el("div", { class: "form" }, el("p", { text: t("ui.class.in_use_body", { name: item.name, count: used }) })),
      actions,
    });
  }

  /**
   * Ask before deleting a class that no image has.
   * @param {{id: string, name: string}} item - the class.
   */
  function confirmDelete(item) {
    const problem = el("p", { class: "field-error", role: "alert" });
    const body = el("div", { class: "form" }, el("p", { text: t("ui.class.delete_body", { name: item.name }) }), problem);
    let deleted = false;
    openDialog({
      title: t("ui.class.delete_title", { name: item.name }),
      body,
      onClose: () => {
        if (deleted) {
          nameInput.focus();  // the button that opened the dialog is gone: continue at the add form
        }
      },
      actions: [
        {
          label: t("ui.class.delete_confirm"),
          kind: "danger",
          onClick: async () => {
            try {
              await api(`${base}/${item.id}`, { method: "DELETE", quiet: true });
            } catch (error) {
              if (!(error instanceof ApiError)) {
                throw error;
              }
              problem.textContent = errorText(error);
              return false;
            }
            deleted = true;
            classes = classes.filter((entry) => entry.id !== item.id);
            draw();
            live.textContent = t("ui.class.deleted", { name: item.name });
            return undefined;
          },
        },
      ],
    });
  }

  /**
   * Add the class typed in the form.
   * @param {SubmitEvent} event - the submit of the form.
   */
  function add(event) {
    event.preventDefault();
    // The field is emptied at once, so a fast typist starts the next name on a clean field; the names wait in a
    // queue and are saved one after the other, in the order they were typed.
    const name = nameInput.value;
    const color = pendingColor;
    nameInput.value = "";
    pendingColor = null;
    paintColorButton();
    nameError.textContent = "";
    nameInput.removeAttribute("aria-invalid");
    adding = adding.then(() => save(name, color));
  }

  /**
   * Save one new class and show it, or show why it was refused.
   * @param {string} name - the name as typed.
   * @param {string|null} color - the chosen colour, or null for the next palette colour.
   * @returns {Promise<void>} resolves when the answer is shown.
   */
  async function save(name, color) {
    try {
      const created = await api(base, { method: "POST", quiet: true, body: { name, color } });
      classes = [...classes, created];
      counts = counts === null ? null : { ...counts, [created.id]: 0 };
      highlight = created.id;
      draw();
      live.textContent = t("ui.class.added", { name: created.name });
    } catch (error) {
      if (!nameInput.value) nameInput.value = name; // give the refused name back to fix it
      if (error instanceof ApiError && NAME_CODES.includes(error.code)) {
        nameError.textContent = errorText(error);
        nameInput.setAttribute("aria-invalid", "true");
      } else if (error instanceof ApiError && error.code === "invalid_color") {
        nameError.textContent = errorText(error);
      } else {
        reportError(error);
      }
    }
    nameInput.focus();
  }

  /**
   * Find the row the dragged row should go before.
   * @param {number} y - the vertical position of the pointer.
   * @returns {Element|null} the row to insert before, or null to put it last.
   */
  function rowAfter(y) {
    const rows = [...list.querySelectorAll(".class-row:not(.is-dragging):not(.is-reserved)")];
    return rows.find((row) => y < row.getBoundingClientRect().top + row.offsetHeight / 2) ?? null;
  }

  list.addEventListener("pointerdown", (event) => {
    const grip = event.target.closest(".class-grip");
    if (grip) {
      grip.closest(".class-row").draggable = true;
    }
  });
  list.addEventListener("dragstart", (event) => {
    dragged = event.target.closest(".class-row");
    if (!dragged) {
      return;
    }
    event.dataTransfer.effectAllowed = "move";
    event.dataTransfer.setData("text/plain", dragged.dataset.class);
    dragged.classList.add("is-dragging");
  });
  list.addEventListener("dragover", (event) => {
    if (!dragged) {
      return;
    }
    event.preventDefault();
    list.insertBefore(dragged, rowAfter(event.clientY));
  });
  list.addEventListener("drop", (event) => event.preventDefault());
  list.addEventListener("dragend", async () => {
    if (!dragged) {
      return;
    }
    const row = dragged;
    dragged = null;
    row.draggable = false;
    row.classList.remove("is-dragging");
    const order = [...list.querySelectorAll(".class-row")].map((entry) => entry.dataset.class);
    if (order.join() === classes.map((entry) => entry.id).join()) {
      return;
    }
    const saved = await reorder(order, { focus: row.dataset.class });
    if (saved) {
      const item = classes.find((entry) => entry.id === row.dataset.class);
      live.textContent = t("ui.class.moved", { name: item.name, position: order.indexOf(item.id) + 1, total: classes.length });
    }
  });

  const form = el(
    "form",
    { class: "class-add", novalidate: true, onsubmit: add },
    el(
      "div",
      { class: "field class-add-name" },
      el("label", { class: "field-label", for: "class-name", text: t("ui.class.name_label") }),
      nameInput,
      nameError,
    ),
    el("div", { class: "field" }, el("span", { class: "field-label", text: t("ui.class.color_label") }), colorButton),
    el("button", { type: "submit", class: "btn btn-primary class-add-button" }, icon("plus"), t("ui.class.add")),
  );

  paintColorButton();
  const listHead = el(
    "div",
    { class: "class-list-head", "aria-hidden": "true" },
    el("span", { class: "class-list-head-name", text: t("ui.project.col.class") }),
    el("span", { class: "class-images", text: t("ui.class.col.images") }),
  );
  root.replaceChildren(
    el("div", { class: "section-head" }, el("h2", { class: "section-title", text: t("ui.project.classes.title") }), count),
    el("p", { class: "muted prose", text: t(introKey(project.type)) }),
    form,
    empty,
    el("div", { class: "class-table" }, listHead, list),
    counted,
    live,
  );
  draw();
  api(`${typePath(project.id, project.type)}/labels/summary`, { quiet: true })
    .then((summary) => {
      counts = summary.per_class;
      const kept = summary.reference?.total ?? 0;
      counted.hidden = kept === 0;
      counted.textContent = t("ui.project.classes.counted", { reference: formatNumber(kept), total: formatNumber(summary.total_images ?? 0) });
      draw();
    })
    .catch(() => {});  // the counts are a help: without them the column shows a dash
}
