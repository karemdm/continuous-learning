/**
 * The Info tab of the Label workspace: the facts about the image on screen (file, size, position in the list,
 * class and how it was set) as a definition list. The screen gives it texts already formatted, so it only draws.
 * @module components/label-info
 */

import { el } from "../shell/dom.js";
import { classSwatch } from "./class-chip.js";
import { t } from "../shell/i18n.js";

/**
 * Create the Info panel.
 * @returns {Object} the panel: `element`, `update(facts)` and `refresh()` (texts again).
 */
export function createLabelInfo() {
  let facts = null;
  const list = el("dl", { class: "info-list" });
  const empty = el("p", { class: "muted", hidden: true });
  const element = el("div", { class: "label-info" }, list, empty);

  /**
   * Add one row.
   * @param {string} key - the text key of the term.
   * @param {...(Node|string)} value - what to show.
   */
  function row(key, ...value) {
    list.append(el("dt", { text: t(key) }), el("dd", {}, ...value));
  }

  /**
   * Draw the facts (or the empty sentence when there is no image).
   */
  function paint() {
    list.replaceChildren();
    empty.hidden = facts !== null;
    empty.textContent = t("ui.label.queue.empty");
    if (facts === null) {
      return;
    }
    row("ui.label.info.file", facts.name);
    row("ui.label.info.size", facts.size);
    row("ui.label.info.position", facts.position);
    row(
      "ui.label.info.class",
      facts.item ? el("span", { class: "class-chip", style: `--c: ${facts.item.color}` }, classSwatch(facts.item), el("span", { class: "class-chip-name", text: facts.item.name })) : t("ui.label.queue.unlabeled"),
    );
    if (facts.how) {
      row("ui.label.info.how", facts.how);
    }
    if (facts.hasReference) {
      row("ui.label.info.reference", t("ui.label.info.reference_hidden"));
    }
  }

  paint();
  return {
    element,
    /**
     * Show the facts of an image.
     * @param {{name: string, size: string, position: string, item: {name: string, color: string}|null, how: string,
     *   hasReference: boolean}|null} next - the facts, or null when no image is on screen. `hasReference` only says that
     *   the dataset gave the image a label; the answer itself never reaches this screen.
     */
    update(next) {
      facts = next;
      paint();
    },
    refresh: paint,
  };
}
