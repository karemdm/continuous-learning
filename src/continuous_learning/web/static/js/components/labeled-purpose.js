/**
 * The question of an import with classes: "What are these labels for?". Three cards (radio buttons):
 *
 * - teach from a few and keep the rest to measure (the default): N images per class become examples and every
 *   other labelled image is kept as a *reference label*, hidden while labelling and used only to measure;
 * - keep all to measure: the person labels from zero and the model is measured against the dataset;
 * - teach from all: every label is an example (evaluation then needs a check set).
 *
 * Under "teach from a few" a table says, for each class, how many images will teach and how many will be kept to
 * measure, live as the choice and N change; the other two cards have nothing to split. The numbers come from the names found and their mapping, so they are what the
 * server will draw (the server draws the exact images; the counts per class do not depend on which).
 * @module components/labeled-purpose
 */

import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";

/** The purposes, in the order of the cards; the first is the default. */
export const PURPOSES = ["teach_some", "measure_all", "teach_all"];
/** The numbers of images per class the person can pick. */
export const PER_CLASS_CHOICES = [1, 3, 5, 10, 20, 50];
/** The default number of images per class that teach. */
export const DEFAULT_PER_CLASS = 10;
const TITLE = {
  teach_some: "ui.labeled.purpose.teach_some.title",
  measure_all: "ui.labeled.purpose.measure_all.title",
  teach_all: "ui.labeled.purpose.teach_all.title",
};
const HELP = {
  teach_some: "ui.labeled.purpose.teach_some.help",
  measure_all: "ui.labeled.purpose.measure_all.help",
  teach_all: "ui.labeled.purpose.teach_all.help",
};

/**
 * Split the images of each class between teaching and measuring.
 * @param {Array<{key: string, name: string, images: number}>} totals - the labelled images of each class.
 * @param {string} purpose - `teach_some`, `measure_all` or `teach_all`.
 * @param {number} perClass - images per class that teach, for `teach_some`.
 * @param {number} [limit] - the images the import labels, when an image can have several classes (boxes): the sum
 *   of the images of each class counts an image once per class, so the totals are capped to it.
 * @param {Set<string>|null} [teachKeys] - with `teach_some`, the keys of the only classes whose images can teach (the
 *   Normal class of an anomaly project: the model learns from Normal images only); the others keep all their images
 *   to measure. Null lets every class teach.
 * @returns {{rows: Array<{key: string, name: string, taught: number, reference: number}>, taught: number, reference: number}}
 *   the counts per class and in all; a class with fewer images than `perClass` teaches with all of them.
 */
export function splitCounts(totals, purpose, perClass, limit = Infinity, teachKeys = null) {
  const rows = totals.map((item) => {
    const only = purpose === "teach_some" && teachKeys !== null && !teachKeys.has(item.key);
    const taught = purpose === "teach_all" ? item.images : purpose === "measure_all" || only ? 0 : Math.min(perClass, item.images);
    return { key: item.key, name: item.name, taught, reference: item.images - taught };
  });
  const all = Math.min(limit, rows.reduce((sum, row) => sum + row.taught + row.reference, 0));
  const reference = Math.min(all, rows.reduce((sum, row) => sum + row.reference, 0));  // the sum of the "Measure" column, so the line agrees with the table
  return { rows, taught: all - reference, reference };
}

/**
 * Create the question.
 * @param {Object} options - how it works.
 * @param {Function} options.onChange - called after the person changes the purpose or the number per class.
 * @param {boolean} [options.anomaly=false] - the project is of the anomaly type: only Normal images teach, so the number
 *   is of Normal images and the texts say that every Defect image is kept to measure.
 * @returns {Object} the chooser: `element`, `values()` (`{purpose, per_class}` for the request), `paint(totals, limit, teachKeys)`
 *   (show the counts of the classes of the import; `limit` caps the totals to the images labelled, `teachKeys` are the
 *   classes that can teach), `hide(hidden)` and `refresh()` (texts again).
 */
export function createPurposeChooser({ onChange, anomaly = false }) {
  let purpose = PURPOSES[0];
  let perClass = DEFAULT_PER_CLASS;
  let totals = [];
  let limit = Infinity;
  let teachKeys = null;
  const legend = el("legend", { class: "field-label" });
  const cards = PURPOSES.map((value) => {
    const input = el("input", { type: "radio", name: "labeled-purpose", id: `labeled-purpose-${value}`, value });
    input.checked = purpose === value;
    input.addEventListener("change", () => {
      purpose = value;
      paint();
      onChange();
    });
    const title = el("span", { class: "purpose-title" });
    const help = el("span", { class: "purpose-help muted" });
    return { value, input, title, help, label: el("label", { class: "purpose-card", for: input.id }, input, el("span", { class: "purpose-text" }, title, help)) };
  });
  const number = el("select", { class: "input", id: "labeled-per-class" }, ...PER_CLASS_CHOICES.map((value) => el("option", { value: String(value), text: formatNumber(value) })));
  number.value = String(perClass);
  number.addEventListener("change", () => {
    perClass = Number(number.value);
    paint();
    onChange();
  });
  const numberLabel = el("label", { class: "field-label", for: "labeled-per-class" });
  const numberField = el("div", { class: "field purpose-number" }, numberLabel, number);
  const note = el("p", { class: "muted purpose-note" });
  const total = el("p", { class: "purpose-total", role: "status" });
  const head = el("tr", {}, ...["class", "taught", "reference"].map((key) => el("th", { scope: "col", "data-col": key })));
  const rows = el("tbody");
  const table = el("table", { class: "table purpose-table" }, el("thead", {}, head), rows);
  const scroll = el("div", { class: "table-frame purpose-scroll" }, table);
  const element = el("fieldset", { class: "purpose" }, legend, el("div", { class: "purpose-cards" }, ...cards.map((card) => card.label)), numberField, note, total, scroll);

  /**
   * Write the texts and the counts for the current choice.
   */
  function paint() {
    legend.textContent = t("ui.labeled.purpose.title");
    for (const card of cards) {
      card.title.textContent = t(TITLE[card.value]);
      card.help.textContent = t(anomaly && card.value === "teach_some" ? "ui.labeled.purpose.teach_some.help_anomaly" : HELP[card.value]);
    }
    numberLabel.textContent = t(anomaly ? "ui.labeled.purpose.per_class_normal" : "ui.labeled.purpose.per_class");
    numberField.hidden = purpose !== "teach_some";
    note.textContent = purpose === "teach_all" ? t("ui.labeled.purpose.teach_all.warning") : t("ui.labeled.purpose.hidden_note");
    const split = splitCounts(totals, purpose, perClass, limit, teachKeys);
    total.textContent = t("ui.labeled.purpose.total", {
      taught: t("ui.labeled.purpose.teach_count", { count: split.taught }),
      reference: t("ui.labeled.purpose.keep_count", { count: split.reference }),
    });
    const labels = { class: t("ui.labeled.purpose.col.class"), taught: t("ui.labeled.purpose.col.taught"), reference: t("ui.labeled.purpose.col.reference") };
    for (const cell of head.children) {
      cell.textContent = labels[cell.dataset.col];
    }
    rows.replaceChildren(
      ...split.rows.map((row) =>
        el(
          "tr",
          {},
          el("th", { scope: "row", "data-label": labels.class, text: row.name }),
          el("td", { class: "map-num", "data-label": labels.taught, text: formatNumber(row.taught) }),
          el("td", { class: "map-num", "data-label": labels.reference, text: formatNumber(row.reference) }),
        ),
      ),
    );
    table.hidden = split.rows.length === 0;
    scroll.hidden = purpose !== "teach_some";  // the split per class only says something when a few teach
  }

  paint();
  return {
    element,
    values: () => ({ purpose, per_class: perClass }),
    /**
     * Show the counts of the classes of the import.
     * @param {Array<{key: string, name: string, images: number}>} next - the labelled images of each class.
     * @param {number} [cap] - the images the import labels, to cap the totals (an image with boxes of two classes is one).
     * @param {Set<string>|null} [only] - the keys of the only classes whose images can teach (null: every class).
     */
    paint(next, cap = Infinity, only = null) {
      totals = next;
      limit = cap;
      teachKeys = only;
      paint();
    },
    /**
     * Show or hide the whole question (nothing to ask when no image gets a class).
     * @param {boolean} hidden - true to hide it.
     */
    hide(hidden) {
      element.hidden = hidden;
    },
    refresh: paint,
  };
}
