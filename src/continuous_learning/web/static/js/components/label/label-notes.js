/**
 * The notes of a Label screen (classes, anomaly, boxes and masks): a reason to come back to the image on screen, or
 * to the selected shape, written while labelling. The Notes tab lists the notes of the image (open first, each with
 * Resolve, the resolved ones under "Show resolved" with Open again), a box to write a new one, and the open notes of
 * the other images of the job, each opening its image. The Note button beside the name of the image (and Shift + T)
 * opens the tab with the focus in the box. A note never changes a label nor what a model learns.
 * @module components/label/label-notes
 */

import { ApiError, api, errorText } from "../../shell/api.js";
import { el } from "../../shell/dom.js";
import { formatDate, formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { keyMatch } from "../../shell/key-catalog.js";
import { scopeQuery } from "../scope-bar.js";

/** The longest note the server takes (`TEXT_MAX` of `data/media/image_notes.py`). */
export const NOTE_MAX = 500;

/**
 * Give the address of the notes of a type, with a query.
 * @param {Object} n - the notes (`projectId` and `type`).
 * @param {Object<string, string>} [query] - the query parameters.
 * @returns {string} the address.
 */
function notesUrl(n, query = {}) {
  const search = new URLSearchParams(query).toString();
  return `/api/projects/${n.projectId}/types/${encodeURIComponent(n.type)}/notes${search ? `?${search}` : ""}`;
}

/**
 * Say who wrote a note and when.
 * @param {{author: string, created: string}} note - the note.
 * @returns {string} for example "You, 15 Dec 2026, 10:12".
 */
function noteMeta(note) {
  const author = note.author === "you" ? t("ui.notes.you") : note.author;
  return t("ui.notes.meta", { author, when: formatDate(note.created) });
}

/**
 * Say what a note is about: the whole image, or a shape (by the words the screen gives it). A screen without
 * shapes says nothing, as a note there is always about the image.
 * @param {Object} n - the notes (`withShapes` and `describeShape`).
 * @param {{shape: string|null}} note - the note.
 * @returns {string|null} for example "Whole image" or "On Car 2"; null on a screen without shapes.
 */
function noteTarget(n, note) {
  if (!n.withShapes) {
    return null;
  }
  if (!note.shape) {
    return t("ui.notes.on_image");
  }
  const words = n.describeShape(note.shape);
  return words ? t("ui.notes.on_shape", { shape: words }) : t("ui.notes.shape_gone");
}

/**
 * Build the line of one note of the image: its text, what and who, and Resolve (or Open again).
 * @param {Object} n - the notes.
 * @param {Object} note - the note.
 * @returns {HTMLElement} the `<li>`.
 */
function noteItem(n, note) {
  const open = note.resolved === null;
  const toggle = el("button", { type: "button", class: `btn btn-sm ${open ? "btn-secondary" : "btn-ghost"} note-resolve`, text: t(open ? "ui.notes.resolve" : "ui.notes.reopen") });
  toggle.addEventListener("click", () => resolve(n, note, open));
  const resolved = open ? [] : [t("ui.notes.resolved_at", { when: formatDate(note.resolved) })];
  const meta = [noteTarget(n, note), noteMeta(note), ...resolved].filter(Boolean).join(" · ");
  return el(
    "li",
    { class: `note-item${open ? "" : " is-resolved"}`, "data-note": String(note.id) },
    el("p", { class: "note-text", text: note.text }),
    el("p", { class: "muted note-meta", text: meta }),
    toggle,
  );
}

/**
 * Build the line of an open note of another image of the job, with the button that opens its image.
 * @param {Object} n - the notes.
 * @param {Object} note - the note.
 * @returns {HTMLElement} the `<li>`.
 */
function otherItem(n, note) {
  const go = el("button", { type: "button", class: "btn btn-ghost btn-sm note-go", text: t("ui.notes.go"), "aria-label": t("ui.notes.go_named", { name: note.name }) });
  go.addEventListener("click", () => {
    n.failure.textContent = n.onOpenImage(note.image) ? "" : t("ui.notes.not_listed");
  });
  return el("li", { class: "note-item note-other" }, el("p", { class: "note-text", text: note.text }), el("p", { class: "muted note-meta", text: note.name }), go);
}

/**
 * Draw the tab and the Note button for what was read.
 * @param {Object} n - the notes.
 */
function paint(n) {
  const mine = n.notes.filter((note) => note.resolved === null);
  const done = n.notes.filter((note) => note.resolved !== null);
  const others = n.others.filter((note) => note.image !== n.image?.id);
  n.title.textContent = t("ui.notes.this_image");
  n.label.textContent = n.selected() ? t("ui.notes.label_shape", { shape: n.describeShape(n.selected()) ?? "" }) : t(n.withShapes ? "ui.notes.label_image" : "ui.notes.label_new");
  n.input.placeholder = t("ui.notes.placeholder");
  n.addText.textContent = t("ui.notes.add");
  n.form.hidden = !n.image;
  n.list.replaceChildren(...mine.map((note) => noteItem(n, note)));
  n.empty.hidden = !n.image || mine.length > 0;
  n.empty.textContent = t("ui.notes.none");
  n.doneBox.hidden = done.length === 0;
  n.doneSummary.textContent = t("ui.notes.show_resolved", { count: formatNumber(done.length) });
  n.doneList.replaceChildren(...done.map((note) => noteItem(n, note)));
  n.otherBox.hidden = others.length === 0;
  n.otherTitle.textContent = t("ui.notes.elsewhere", { count: formatNumber(others.length) });
  n.otherList.replaceChildren(...others.map((note) => otherItem(n, note)));
  paintButton(n, mine.length);
  n.onCount(mine.length);
}

/**
 * Draw the Note button beside the name of the image: its text and, with open notes, their number.
 * @param {Object} n - the notes.
 * @param {number} count - the open notes of the image.
 */
function paintButton(n, count) {
  n.button.hidden = !n.image;
  const name = t(n.withShapes ? "ui.notes.button_title" : "ui.notes.button_title_image", { key: n.key });
  n.button.title = name;
  n.button.setAttribute("aria-label", count > 0 ? `${name}. ${t("ui.notes.open_count", { count })}` : name);
  n.buttonText.textContent = t("ui.notes.button");
  n.buttonCount.hidden = count === 0;
  n.buttonCount.textContent = formatNumber(count);
}

/**
 * Read the notes of the image on screen and the open notes of the job, then draw them. The open notes of the job are
 * read again only when asked (a note written or resolved, the tab opened) or when the job changed: the next image
 * of the same job does not change them.
 * @param {Object} n - the notes.
 * @param {boolean} [all] - read the open notes of the job too, even when the job is the same.
 */
async function read(n, all = true) {
  const image = n.image;
  const scope = n.scope();
  const job = notesUrl(n, { ...(scope ? scopeQuery(scope) : {}), state: "open" });
  try {
    const [mine, others] = await Promise.all([
      image ? api(notesUrl(n, { image: image.id }), { quiet: true }) : { notes: [] },
      all || job !== n.othersUrl ? api(job, { quiet: true }) : { notes: n.others },
    ]);
    if (image !== n.image) {
      return;  // another image came on screen meanwhile
    }
    n.notes = mine.notes;
    n.others = others.notes;
    n.othersUrl = job;
    n.failure.textContent = "";
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    n.failure.textContent = errorText(error);
  }
  paint(n);
}

/**
 * Write the note typed in the box, about the selected shape or else the image.
 * @param {Object} n - the notes.
 * @param {boolean} [leave] - give the keys back to the image once written (Enter), else stay in the box (Add).
 */
async function add(n, leave = false) {
  if (!n.image) {
    return;
  }
  const body = { image: n.image.id, text: n.input.value, shape: n.selected() };
  try {
    await api(notesUrl(n), { method: "POST", body, quiet: true });
    n.input.value = "";
    await read(n);
    if (leave) {
      n.onLeave();
    } else {
      n.input.focus();
    }
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    n.failure.textContent = errorText(error);
  }
}

/**
 * Resolve a note, or open it again.
 * @param {Object} n - the notes.
 * @param {Object} note - the note.
 * @param {boolean} resolved - true to resolve.
 */
async function resolve(n, note, resolved) {
  try {
    await api(`${notesUrl(n)}/${note.id}/resolve`, { method: "POST", body: { resolved }, quiet: true });
    await read(n);
    n.element.querySelector(".note-resolve, .notes-input")?.focus();
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    n.failure.textContent = errorText(error);
  }
}

/**
 * The keys of the box of a note: Enter adds the note and gives the keys back to the image, Esc leaves the box.
 * @param {Object} n - the notes.
 * @param {KeyboardEvent} event - the key.
 */
function onNoteKey(n, event) {
  if (event.key === "Enter") {
    event.preventDefault();
    add(n, true);
  } else if (event.key === "Escape") {
    event.preventDefault();
    event.stopPropagation();
    n.onLeave();
  }
}

/**
 * Build the parts of the tab: the notes of the image, the box to write one, the resolved ones and those of the job.
 * @param {Object} n - the notes.
 */
function build(n) {
  n.title = el("h3", { class: "label-history-title", id: "label-notes-title" });
  n.list = el("ul", { class: "note-list", role: "list" });
  n.empty = el("p", { class: "muted note-empty" });
  n.label = el("label", { class: "field-label", for: "label-note-text" });
  n.input = el("input", { type: "text", class: "input notes-input", id: "label-note-text", maxlength: String(NOTE_MAX), autocomplete: "off" });
  n.input.addEventListener("keydown", (event) => onNoteKey(n, event));
  n.addText = el("span");
  const addButton = el("button", { type: "button", class: "btn btn-secondary btn-sm note-add" }, icon("plus"), n.addText);
  addButton.addEventListener("click", () => add(n));
  n.failure = el("p", { class: "field-error", role: "alert" });
  n.form = el("div", { class: "note-form" }, n.label, n.input, addButton);
  n.doneSummary = el("summary", {});
  n.doneList = el("ul", { class: "note-list", role: "list" });
  n.doneBox = el("details", { class: "note-done" }, n.doneSummary, n.doneList);
  n.otherTitle = el("h3", { class: "label-history-title" });
  n.otherList = el("ul", { class: "note-list", role: "list" });
  n.otherBox = el("section", { class: "note-others" }, n.otherTitle, n.otherList);
  n.element = el("section", { class: "label-notes", "aria-labelledby": "label-notes-title" }, n.title, n.list, n.empty, n.form, n.failure, n.doneBox, n.otherBox);
  n.buttonText = el("span");
  n.buttonCount = el("span", { class: "count note-count" });
  n.button = el("button", { type: "button", class: "btn btn-ghost btn-sm label-note-button", id: "label-note-button", hidden: true }, icon("note"), n.buttonText, n.buttonCount);
}

/**
 * Give nothing: the selected shape and the words of a shape of a screen without shapes, and the default `onCount`.
 * @returns {null} null.
 */
function none() {
  return null;
}

/**
 * Make the notes of a Label screen.
 * @param {Object} options - how it works.
 * @param {string} options.projectId - the project id.
 * @param {string} options.type - the annotation type of the screen.
 * @param {Function} options.scope - gives the task and job of the screen (`{task, job}`), or null for the project.
 * @param {Function} [options.selected] - gives the id of the selected shape, or null (a screen without shapes: none).
 * @param {Function} [options.describeShape] - gives the words of a shape by its id, or null when it is gone.
 * @param {Function} options.onOpen - shows the Notes tab.
 * @param {Function} options.onOpenImage - opens an image of the list by its id; false when the list does not hold it.
 * @param {Function} [options.onCount] - gets the number of open notes of the image after each read.
 * @param {Function} [options.onLeave] - gives the keys back to the image (Enter wrote the note, or Esc in the box).
 * @returns {{element: HTMLElement, button: HTMLElement, show: Function, focus: Function, open: Function, refresh: Function, count: Function, keyText: Function}}
 *   the notes: `element` is the panel of the tab, `button` the Note button for the head of the image, `show(image)`
 *   reads the notes of a new image, `open()` shows the tab with the focus in the box, `refresh()` draws the texts
 *   again, `count()` gives the open notes of the image and `keyText()` the words of Shift + T (a screen without
 *   shapes speaks of the image only).
 */
function createLabelNotes({ projectId, type, scope, selected = null, describeShape = null, onOpen, onOpenImage, onCount = null, onLeave = null }) {
  const n = { projectId, type, scope, withShapes: selected !== null, selected: selected ?? none, describeShape: describeShape ?? none, onOpenImage, onCount: onCount ?? none, onLeave: onLeave ?? none, image: null, notes: [], others: [], othersUrl: null, key: "Shift + T" };
  build(n);
  n.button.addEventListener("click", () => openNotes(n, onOpen));
  paint(n);
  return {
    element: n.element,
    button: n.button,
    show: (image) => showImage(n, image),
    focus: () => n.input.focus(),
    open: () => openNotes(n, onOpen),
    refresh: () => paint(n),
    count: () => n.notes.filter((note) => note.resolved === null).length,
    keyText: () => t(n.withShapes ? "ui.notes.key" : "ui.notes.key_image"),
  };
}

/**
 * Read the notes of the image that came on screen (the same image again keeps what is typed).
 * @param {Object} n - the notes.
 * @param {Object|null} image - the image on screen.
 */
function showImage(n, image) {
  if (image?.id === n.image?.id) {
    return;
  }
  n.image = image;
  n.notes = [];
  n.input.value = "";
  n.failure.textContent = "";
  paint(n);
  read(n, false);
}

/**
 * Show the Notes tab with the focus in the box (and the label of the box saying what the note will be about).
 * @param {Object} n - the notes.
 * @param {Function} onOpen - shows the tab.
 */
function openNotes(n, onOpen) {
  onOpen();
  paint(n);
  n.input.focus();
  read(n);  // a note written in another tab since shows
}

/**
 * Open an image of the list of the screen by its id.
 * @param {Object} s - the state of the screen (`queue`).
 * @param {string} id - the image id.
 * @returns {boolean} false when the list on screen does not hold the image (another segment, or not read yet).
 */
function openImage(s, id) {
  const index = s.queue.indexOfId(id);
  if (index >= 0) {
    s.queue.select(index);
  }
  return index >= 0;
}

/**
 * Make the notes of a Label screen and put the Note button beside the name of the image.
 * @param {Object} s - the state of the screen (`project`, `scope`, `queue` and, once built, `tabs`).
 * @param {HTMLElement} badge - the flag badge beside the name; the Note button goes after it.
 * @param {{selected?: Function, describeShape?: Function}} [shapes] - the selected shape and its words (boxes and masks).
 * @returns {Object} the notes (`createLabelNotes`).
 */
export function labelNotes(s, badge, shapes = {}) {
  const notes = createLabelNotes({
    projectId: s.project.id,
    type: s.project.type,
    scope: () => s.scope,
    ...shapes,
    onOpen: () => s.tabs.show("notes"),
    onOpenImage: (id) => openImage(s, id),
    onCount: () => s.tabs?.refresh(),
    onLeave: () => s.canvas.element.focus({ preventScroll: true }),
  });
  badge.after(notes.button);
  return notes;
}

/**
 * Give the Notes tab of the side panel, with the open notes of the image as its count.
 * @param {Object} s - the state of the screen (`notes`).
 * @returns {Object} the tab, for `createLabelTabs`.
 */
export function notesTab(s) {
  return { id: "notes", label: "ui.notes.tab", panel: s.notes.element, count: () => s.notes.count() || null };
}

/**
 * The Note shortcut of a Label screen: Shift + T shows the Notes tab with the focus in the box.
 * @param {Object} s - the state of the screen (`queue` and `notes`).
 * @returns {Object} the shortcut, for `registerScopedHotkeys`.
 */
export function noteKey(s) {
  return {
    ...keyMatch("label.note", () => s.queue.current() !== null),
    description: () => s.notes.keyText(),
    handler: () => s.notes.open(),
  };
}
