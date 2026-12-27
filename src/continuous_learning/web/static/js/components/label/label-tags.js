/**
 * The tags of a Label screen (images, boxes and shapes): the tag filter of the queue, beside the filters of state
 * and class, and the tags of the image on screen in the Info tab, which can be added, removed and renamed there.
 * Tags only help to find images; they never change a label nor what a model learns.
 *
 * A change of tags is written into the images of the queue already read. The queue keeps its images in place even
 * when one no longer matches the tag filter (as after a label), so the strip never jumps under the person's eyes.
 * @module components/label/label-tags
 */

import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";
import { applyTagChange } from "../image-tags.js";
import { createTagEditor } from "../tag-editor.js";
import { NO_TAGS, createTagFilter, renameChosen, tagQuery } from "../tag-filter.js";

/**
 * Build the tag filter of the queue (the filter bar draws it after "By class": its `after`).
 * @param {Object} s - the state of the screen (`project`, and `queue` once built).
 * @param {Object<string, string>} scope - the query parameters of the queue without the tags.
 * @returns {HTMLElement} the filter.
 */
export function queueTagFilter(s, scope) {
  s.tags = NO_TAGS;
  s.tagFilter = createTagFilter({ projectId: s.project.id, onChange: (chosen) => filterByTags(s, scope, chosen) });
  return s.tagFilter.element;
}

/**
 * Show the images of the queue that have the tags chosen (with the other filters), from the first one.
 * @param {Object} s - the state of the screen.
 * @param {Object<string, string>} scope - the query parameters of the queue without the tags.
 * @param {{names: string[], mode: string}} chosen - the tags and `any` or `all`.
 * @returns {Promise<boolean>} resolves when the first page is shown.
 */
export function filterByTags(s, scope, chosen) {
  s.tags = { names: [...chosen.names], mode: chosen.mode };
  return s.queue.setScope({ ...scope, ...tagQuery(s.tags) });
}

/**
 * Make the tag section of the Info tab.
 * @param {Object} s - the state of the screen.
 * @returns {{element: HTMLElement, show: Function, refresh: Function}} the section; `show(image)` draws the tags of
 *   the image on screen (null for none) and `refresh()` writes its texts again after a change of the language.
 */
export function labelTagSection(s) {
  const editor = createTagEditor({ projectId: s.project.id, onChange: (change) => onTagChange(s, change) });
  const title = el("h3", { class: "label-history-title", id: "label-tags-title", text: t("ui.tags.title") });
  const element = el("section", { class: "label-tags", "aria-labelledby": "label-tags-title" }, title, editor.element);
  return {
    element,
    show: (image) => editor.show(image ? [image] : []),
    refresh: () => retextTags(title, editor),
  };
}

/**
 * Write the texts of the tag section again after a change of the language.
 * @param {HTMLElement} title - the heading of the section.
 * @param {{refresh: Function}} editor - the tag editor.
 */
function retextTags(title, editor) {
  title.textContent = t("ui.tags.title");
  editor.refresh();
}

/**
 * Write a change of tags into the images of the queue already read and count the tags of the filter again. A tag
 * of the filter that is renamed takes its new name there too: the same images match, so the queue stays in place
 * and only its next pages ask for the new name.
 * @param {Object} s - the state of the screen (`queueScope`: the query parameters of the queue without the tags).
 * @param {{kind: string, ids?: string[], name: string, to?: string}} change - what changed.
 */
export function onTagChange(s, change) {
  const images = [];
  for (let index = 0; s.queue.itemAt(index); index += 1) {
    images.push(s.queue.itemAt(index));
  }
  applyTagChange(images, change);
  const chosen = s.tags ?? NO_TAGS;
  const renamed = renameChosen(chosen, change);
  if (renamed !== chosen) {
    s.tags = renamed;
    s.tagFilter?.set(renamed);
    s.queue.setScope({ ...s.queueScope, ...tagQuery(renamed) }, true);
  }
  s.tagFilter?.reload();
}
