/**
 * The progress of labelling: "N of M labelled", a bar split into one coloured segment per class (so the balance of
 * the classes is visible at a glance) and, unless `legend` is off, the biggest classes with their counts. The
 * workspace header uses it as one line (text and bar) and leaves the counts to the class list. It is redrawn from the
 * `/labels/summary` numbers whenever they change.
 * @module components/label-progress
 */

import { el } from "../shell/dom.js";
import { classSwatch } from "./class-chip.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { progressSentence } from "../shell/progress.js";

const LEGEND_MAX = 8;

/**
 * Create the progress block.
 * @param {Object} options - how it works.
 * @param {Array<{id: string, name: string, color: string}>} options.classes - the classes of the project.
 * @param {boolean} [options.legend=true] - list the biggest classes with their counts under the bar.
 * @param {Function} [options.words] - translates a text key (`wordsFor` of `shape-words.js` says shapes, not boxes, in a
 *   segmentation type).
 * @returns {Object} the block: `element`, `update(summary)`, `setClasses(classes)` and `refresh()`.
 */
export function createLabelProgress({ classes: initial, legend: withLegend = true, words = t, hint = "ui.label.progress.hint" }) {
  let classes = initial;
  let summary = { total_images: 0, labeled: 0, unlabeled: 0, per_class: {} };
  const text = el("p", { class: "progress-text", "aria-live": "polite" });
  const bar = el("div", { class: "progress-bar", role: "progressbar", "aria-valuemin": "0" });
  const legend = el("ul", { class: "progress-legend" });
  const element = el("section", { class: "progress", "aria-label": t("ui.label.progress.title") }, text, bar, ...(withLegend ? [legend] : []));

  /**
   * Draw the numbers.
   */
  function paint() {
    const { total_images: total, labeled, per_class: perClass } = summary;
    const done = total > 0 && labeled === total;
    element.setAttribute("aria-label", t("ui.label.progress.title"));
    const sentence = progressSentence(labeled, total);
    text.title = words(hint);
    text.replaceChildren(...[done ? el("span", { class: "progress-done" }, icon("check"), t("ui.label.progress.done")) : null, sentence].filter(Boolean));
    bar.setAttribute("aria-valuemax", String(total));
    bar.setAttribute("aria-valuenow", String(labeled));
    bar.setAttribute("aria-valuetext", sentence);
    const used = classes.filter((item) => (perClass[item.id] ?? 0) > 0);
    bar.replaceChildren(
      ...used.map((item) => el("span", { class: "progress-seg", style: `--c: ${item.color}; flex-grow: ${perClass[item.id]}`, title: `${item.name}: ${formatNumber(perClass[item.id])}` })),
      el("span", { class: "progress-rest", style: `flex-grow: ${Math.max(0, summary.unlabeled)}`, title: t("ui.label.progress.unlabeled", { count: summary.unlabeled }) }),
    );
    const top = [...used].sort((a, b) => perClass[b.id] - perClass[a.id]).slice(0, LEGEND_MAX);
    legend.replaceChildren(
      ...[...top.map((item) =>
        el("li", { class: "progress-class", style: `--c: ${item.color}` }, classSwatch(item), el("span", { class: "progress-class-name", text: item.name }), el("strong", { text: formatNumber(perClass[item.id]) })),
      ), used.length > top.length ? el("li", { class: "progress-more muted", text: t("ui.label.progress.more", { count: used.length - top.length }) }) : null].filter(Boolean),
    );
  }

  paint();
  return {
    element,
    /**
     * Show new numbers.
     * @param {Object} next - the answer of `GET /api/projects/{id}/types/{type}/labels/summary`.
     */
    update(next) {
      summary = next;
      paint();
    },
    /**
     * Give the block other classes (names and colours).
     * @param {Array<{id: string, name: string, color: string}>} next - the classes.
     */
    setClasses(next) {
      classes = next;
      paint();
    },
    refresh: paint,
  };
}
