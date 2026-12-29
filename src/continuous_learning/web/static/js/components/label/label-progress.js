/**
 * The progress of labelling in the header of the Label workspace, on one line: "N of M labelled" and a bar split into
 * one coloured segment per class (so the balance of the classes is visible at a glance); the counts are in the class
 * list. It is redrawn from the `/labels/summary` numbers whenever they change.
 * @module components/label/label-progress
 */

import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { progressSentence } from "../../shell/progress.js";

/**
 * Build the filled part of the bar: as wide as the labelled share of the images, split by class. The class counts
 * can add up to more or less than the labelled images (an image with two classes, an image with no object), so they
 * only share the filled part; the labelled images no class covers get a plain segment.
 * @param {Array<{id: string, name: string, color: string}>} used - the classes with at least one label.
 * @param {Object<string, number>} perClass - the count of each class.
 * @param {number} labeled - how many images are labelled.
 * @param {number} total - how many images there are.
 * @returns {HTMLElement} the filled part.
 */
function fill(used, perClass, labeled, total) {
  const share = total > 0 ? Math.min(100, (100 * labeled) / total) : 0;
  const counted = used.reduce((sum, item) => sum + perClass[item.id], 0);
  const plain = Math.max(0, labeled - counted);
  return el(
    "span",
    { class: "progress-fill", style: `inline-size: ${share}%`, "data-empty": String(labeled === 0) },
    ...used.map((item) => el("span", { class: "progress-seg", style: `--c: ${item.color}; flex-grow: ${perClass[item.id]}`, title: `${item.name}: ${formatNumber(perClass[item.id])}` })),
    plain > 0 ? el("span", { class: "progress-seg progress-plain", style: `flex-grow: ${plain}` }) : null,
  );
}

/**
 * Draw the numbers.
 * @param {Object} p - the block: the `summary` (with `kept`, the images kept to measure, when the screen counts them
 *   apart) and `classes` shown, the `words` function and `hint` key, and the
 *   `element`, `text` and `bar` it draws into.
 */
function paintProgress(p) {
  const { summary, classes, words, hint, element, text, bar } = p;
  const { total_images: total, labeled, per_class: perClass } = summary;
  const done = total > 0 && labeled === total;
  element.setAttribute("aria-label", t("ui.label.progress.title"));
  const sentence = progressSentence(labeled, total);
  // the images kept to measure are not in the count: said next to it, so 100% does not read as every image
  const kept = summary.kept > 0 ? ` · ${t("ui.data.count.references", { number: formatNumber(summary.kept) })}` : "";
  text.title = words(hint);
  text.replaceChildren(done ? el("span", { class: "progress-done" }, icon("check"), sentence) : sentence, kept);  // the check and the count say it once
  bar.setAttribute("aria-label", t("ui.label.progress.title"));
  bar.setAttribute("aria-valuemax", String(total));
  bar.setAttribute("aria-valuenow", String(labeled));
  bar.setAttribute("aria-valuetext", sentence);
  const used = classes.filter((item) => (perClass[item.id] ?? 0) > 0);
  bar.replaceChildren(fill(used, perClass, labeled, total), el("span", { class: "progress-rest", title: t("ui.label.progress.unlabeled", { count: summary.unlabeled }) }));
}

/**
 * Create the progress block.
 * @param {Object} options - how it works.
 * @param {Array<{id: string, name: string, color: string}>} options.classes - the classes of the project.
 * @param {Function} [options.words] - translates a text key (`wordsFor` of `shape-words.js` says shapes, not boxes, in a
 *   segmentation type).
 * @param {string} [options.hint] - the text key of the tooltip of the sentence.
 * @returns {Object} the block: `element`, `update(summary)`, `setClasses(classes)` and `refresh()`.
 */
export function createLabelProgress({ classes: initial, words = t, hint = "ui.label.progress.hint" }) {
  const text = el("p", { class: "progress-text", "aria-live": "polite" });
  const bar = el("div", { class: "progress-bar", role: "progressbar", "aria-valuemin": "0" });
  const element = el("section", { class: "progress", "aria-label": t("ui.label.progress.title") }, text, bar);

  const block = { classes: initial, summary: { total_images: 0, labeled: 0, unlabeled: 0, per_class: {} }, words, hint, element, text, bar };
  const paint = () => paintProgress(block);
  paint();
  return {
    element,
    /**
     * Show new numbers.
     * @param {Object} next - the answer of `GET /api/projects/{id}/types/{type}/labels/summary`.
     */
    update(next) {
      block.summary = next;
      paint();
    },
    /**
     * Give the block other classes (names and colours).
     * @param {Array<{id: string, name: string, color: string}>} next - the classes.
     */
    setClasses(next) {
      block.classes = next;
      paint();
    },
    refresh: paint,
  };
}
