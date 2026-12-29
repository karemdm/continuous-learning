/**
 * The tag editor: the tags of some images as chips (each one can be renamed or taken off) and a box to add a tag,
 * which suggests the tags the project already has. The same editor serves the selection of the Data page, the
 * lightbox and, later, the Info tab of Label; it changes the images it was given (their `tags`) and says what
 * changed, so the screen around it can show it at once.
 * @module components/tag-editor
 */

import { ApiError, errorText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { showToast } from "../shell/toast.js";
import { TAG_MAX, addTag, applyTagChange, listTags, removeTag, renameTag, sameTag } from "./image-tags.js";

let editors = 0;

/**
 * Count the tags of some images: each tag with how many of them have it.
 * @param {Array<{tags?: string[]}>} images - the images.
 * @returns {Array<{name: string, count: number}>} the tags, sorted by name.
 */
export function countTags(images) {
  const found = [];
  for (const image of images) {
    for (const tag of image.tags ?? []) {
      const known = found.find((item) => sameTag(item.name, tag));
      if (known) {
        known.count += 1;
      } else {
        found.push({ name: tag, count: 1 });
      }
    }
  }
  return found.sort((a, b) => a.name.localeCompare(b.name, undefined, { sensitivity: "base" }));
}

/**
 * Create the editor.
 * @param {Object} options - how it works.
 * @param {string} options.projectId - the project.
 * @param {Function} options.onChange - called with each change (`{kind: "add"|"remove"|"rename", ids?, name,
 *   to?}`) once the server took it, after the images given to `show` have it.
 * @returns {{element: HTMLElement, show: Function, focus: Function, refresh: Function}} the editor, `show(images)`
 *   (draw the tags of these images; they are changed in place), `focus()` (put the focus in the box to add a tag) and
 *   `refresh()` (write the texts again after a change of the language).
 */
export function createTagEditor({ projectId, onChange }) {
  editors += 1;
  const id = `tag-editor-${editors}`;
  const s = { projectId, onChange, images: [], renaming: null };
  s.list = el("ul", { class: "tag-list", "aria-label": t("ui.tags.title") });
  s.input = el("input", { class: "input tag-input", id: `${id}-input`, maxlength: String(TAG_MAX), autocomplete: "off", list: `${id}-known`, placeholder: t("ui.tags.placeholder") });
  s.known = el("datalist", { id: `${id}-known` });
  s.error = el("p", { class: "field-error", role: "alert" });
  s.addText = el("span", { text: t("ui.tags.add") });
  s.addLabel = el("label", { class: "field-label", for: s.input.id, text: t("ui.tags.add_label") });
  const add = el("button", { type: "submit", class: "btn btn-secondary btn-sm" }, icon("plus"), s.addText);
  const form = el("form", { class: "tag-add" }, s.addLabel, el("div", { class: "tag-add-row" }, s.input, add), s.known);
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    submitAdd(s);
  });
  s.input.addEventListener("keydown", (event) => clearOnEscape(event, s.input));
  s.input.addEventListener("focus", () => readKnown(s));  // only a person who types a tag needs the list
  const element = el("div", { class: "tag-editor" }, s.list, form, s.error);
  return { element, show: (images) => show(s, images), focus: () => s.input.focus(), refresh: () => refresh(s) };
}

/**
 * Write the texts again after a change of the language, and draw the chips again.
 * @param {Object} s - the state of the editor.
 */
function refresh(s) {
  s.list.setAttribute("aria-label", t("ui.tags.title"));
  s.input.placeholder = t("ui.tags.placeholder");
  s.addText.textContent = t("ui.tags.add");
  s.addLabel.textContent = t("ui.tags.add_label");
  paint(s);
}

/**
 * Empty the box on Esc while it holds text (the dialog around it stays open); an empty box lets Esc through.
 * @param {KeyboardEvent} event - the key press.
 * @param {HTMLInputElement} input - the box.
 */
function clearOnEscape(event, input) {
  if (event.key === "Escape" && input.value !== "") {
    event.preventDefault();
    event.stopPropagation();
    input.value = "";
  }
}

/**
 * Draw the tags of the images.
 * @param {Object} s - the state of the editor.
 * @param {Array<{id: string, tags?: string[]}>} images - the images.
 */
function show(s, images) {
  s.images = images;
  s.renaming = null;
  s.error.textContent = "";
  paint(s);
}

/**
 * Read the tags of the project for the suggestions of the box, each time it takes the focus (another tab may have
 * added one).
 * @param {Object} s - the state of the editor.
 */
function readKnown(s) {
  listTags(s.projectId).then((tags) => s.known.replaceChildren(...tags.map((tag) => el("option", { value: tag.name }))), () => {});
}

/**
 * Draw the chips.
 * @param {Object} s - the state of the editor.
 */
function paint(s) {
  const tags = countTags(s.images);
  if (tags.length === 0) {
    s.list.replaceChildren(el("li", { class: "muted tag-none", text: t("ui.tags.none") }));
    return;
  }
  s.list.replaceChildren(...tags.map((tag) => (s.renaming !== null && sameTag(s.renaming, tag.name) ? renameRow(s, tag.name) : chip(s, tag))));
}

/**
 * Build the chip of one tag: its name (a button that renames it), how many of the images have it, and a button
 * that takes it off.
 * @param {Object} s - the state of the editor.
 * @param {{name: string, count: number}} tag - the tag.
 * @returns {HTMLElement} the item.
 */
function chip(s, tag) {
  const some = s.images.length > 1 ? el("span", { class: "tag-count", text: t("ui.tags.count", { count: tag.count, total: formatNumber(s.images.length), number: formatNumber(tag.count) }) }) : null;
  const name = el("button", { type: "button", class: "tag-name", title: t("ui.tags.rename", { name: tag.name }), "aria-label": t("ui.tags.rename", { name: tag.name }) }, el("span", { class: "tag-text", text: tag.name }), some);
  name.addEventListener("click", () => startRename(s, tag.name));
  const off = el("button", { type: "button", class: "tag-off", "aria-label": t("ui.tags.remove", { name: tag.name }), title: t("ui.tags.remove", { name: tag.name }) }, icon("close"));
  off.addEventListener("click", () => submitRemove(s, tag.name));
  return el("li", { class: "tag-chip" }, name, off);
}

/**
 * Build the row that renames a tag: a box with its name, Save and Cancel (Enter and Esc too).
 * @param {Object} s - the state of the editor.
 * @param {string} name - the tag.
 * @returns {HTMLElement} the item.
 */
function renameRow(s, name) {
  const box = el("input", { class: "input tag-input", value: name, maxlength: String(TAG_MAX), "aria-label": t("ui.tags.rename", { name }) });
  const save = el("button", { type: "submit", class: "btn btn-primary btn-sm", text: t("ui.tags.rename_save") });
  const cancel = el("button", { type: "button", class: "btn btn-ghost btn-sm", text: t("ui.tags.cancel") });
  const form = el("form", { class: "tag-rename" }, box, save, cancel);
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    submitRename(s, name, box.value);
  });
  cancel.addEventListener("click", () => startRename(s, null));
  box.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      event.preventDefault();  // Esc leaves the rename, not the dialog around it
      event.stopPropagation();
      startRename(s, null);
    }
  });
  window.setTimeout(() => box.select(), 0);
  return el("li", { class: "tag-chip is-renaming" }, form);
}

/**
 * Open (or close, with null) the rename row of a tag.
 * @param {Object} s - the state of the editor.
 * @param {string|null} name - the tag.
 */
function startRename(s, name) {
  s.renaming = name;
  s.error.textContent = "";
  paint(s);
  if (name === null) {
    s.input.focus();
  }
}

/**
 * Send a change, then write it into the images, draw it and tell the page.
 * @param {Object} s - the state of the editor.
 * @param {Function} request - sends it; resolves with the change to apply, or null when nothing changed.
 */
async function send(s, request) {
  s.error.textContent = "";
  let change;
  try {
    change = await request();
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    s.error.textContent = errorText(error);
    return;
  }
  s.renaming = null;
  if (change !== null) {
    applyTagChange(s.images, change);
    s.onChange(change);
  }
  paint(s);
}

/**
 * Add the tag typed in the box to every image of the editor.
 * @param {Object} s - the state of the editor.
 */
async function submitAdd(s) {
  const typed = s.input.value.trim().replace(/\s+/g, " ");
  if (typed === "") {
    s.error.textContent = t("error.tag_name_empty");
    return;
  }
  const name = countTags(s.images).find((tag) => sameTag(tag.name, typed))?.name ?? [...s.known.options].map((option) => option.value).find((known) => sameTag(known, typed)) ?? typed;
  await send(s, async () => {
    const ids = await addTag(s.projectId, s.images.map((image) => image.id), name);
    s.input.value = "";
    showToast(t("ui.tags.added", { count: ids.length, name, images: formatNumber(ids.length) }), { kind: "ok" });
    return { kind: "add", ids, name };
  });
  s.input.focus();
}

/**
 * Take a tag off every image of the editor.
 * @param {Object} s - the state of the editor.
 * @param {string} name - the tag.
 */
function submitRemove(s, name) {
  send(s, async () => {
    const ids = await removeTag(s.projectId, s.images.map((image) => image.id), name);
    showToast(t("ui.tags.removed", { count: ids.length, name, images: formatNumber(ids.length) }), { kind: "ok" });
    return { kind: "remove", ids, name };
  });
  s.input.focus();
}

/**
 * Rename a tag on every image of the project.
 * @param {Object} s - the state of the editor.
 * @param {string} name - the tag.
 * @param {string} typed - the new name.
 * @returns {Promise<void>} resolves when the chips are drawn again (the focus on the renamed one).
 */
async function submitRename(s, name, typed) {
  let to = name;
  await send(s, async () => {
    const answer = await renameTag(s.projectId, name, typed);
    to = answer.name;
    showToast(t("ui.tags.renamed", { count: answer.images, name: answer.name, images: formatNumber(answer.images) }), { kind: "ok" });
    return { kind: "rename", name, to: answer.name };
  });
  const renamed = [...s.list.querySelectorAll(".tag-name")].find((button) => sameTag(button.querySelector(".tag-text").textContent, to));
  (s.list.querySelector(".tag-rename input") ?? renamed ?? s.input).focus();  // a refused name keeps its box
}
