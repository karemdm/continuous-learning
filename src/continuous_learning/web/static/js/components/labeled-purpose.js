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
 * server will draw (the server draws the exact images; the counts per class do not depend on which). Where an image can
 * show several classes (boxes, polygons and masks) the counts come from the sets of classes of the images (`planSets`,
 * the rule of the apply, `reference_split.plan_sets`): an image teaches for every class it shows, so a row counts the
 * images of its class and the rows can add up to more than the images.
 *
 * With `keep` a class that would keep fewer than `keep` images to measure teaches with fewer (`examplesOf`, the rule
 * of the apply, `reference_split.examples_of`; where an image can show several classes, counted in the images that
 * show the class), and a note names the classes that still keep fewer, with how many each keeps and how many more images
 * to import.
 * @module components/labeled-purpose
 */

import { el } from "../shell/dom.js";
import { formatList, formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";

/** The purposes, in the order of the cards; the first is the default. */
const PURPOSES = ["teach_some", "measure_all", "teach_all"];
/** The numbers of images per class the person can pick. */
const PER_CLASS_CHOICES = [1, 3, 5, 10, 20, 50];
/** The default number of images per class that teach. */
const DEFAULT_PER_CLASS = 10;
/** The reference images per class below which a version is not measured (`reference_split.MEASURE_FLOOR`). */
export const MEASURE_FLOOR = 10;
/** The images per class kept to measure when the class can spare them (`reference_split.KEEP_TO_MEASURE`). */
export const KEEP_TO_MEASURE = 13;
/** The fewest examples per class the margin leaves (`reference_split.LEAST_EXAMPLES`). */
const LEAST_EXAMPLES = 5;
/** The classes named in the note on the classes short of images to measure. */
const SHORT_SHOWN = 5;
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
 * Compare two lists of numbers, the first difference deciding and a shorter list coming first (as Python compares).
 * @param {number[]} a - a list.
 * @param {number[]} b - another list.
 * @returns {number} negative when `a` comes first, positive when `b` does, 0 when they are equal.
 */
function compareLists(a, b) {
  for (let index = 0; index < Math.min(a.length, b.length); index += 1) {
    if (a[index] !== b[index]) {
      return a[index] - b[index];
    }
  }
  return a.length - b.length;
}

/**
 * Compare two texts by their characters, as Python compares strings.
 * @param {string} a - a text.
 * @param {string} b - another text.
 * @returns {number} -1, 0 or 1.
 */
function compareTexts(a, b) {
  return a < b ? -1 : a > b ? 1 : 0;
}

/**
 * Count how many images of each set of classes teach, so every class gets `perClass` when it can: the rule of the apply
 * (`reference_split.plan_sets`, kept the same). The number of a class is `examplesOf` the images that show it. The
 * classes are served from the one with the fewest images (then by name, ignoring case); while a class has fewer
 * examples than its number, images that show it are taken from the set where the fewest other classes already have
 * their number, then the most still need one, then the set of the
 * classes served first; as many at once as keep that rank. The set with no class (images of No object) gives `perClass`.
 * @param {Array<{keys: string[], images: number}>} sets - the images that show exactly each set of classes.
 * @param {number} perClass - the examples each class should get.
 * @param {Map<string, string>} names - the name of each class key.
 * @param {number} [keep] - the images each class keeps to measure when it can spare them (`examplesOf`; 0: no margin).
 * @returns {{taken: number[], have: Map<string, number>, target: Map<string, number>}} the images of each set that
 *   teach (in the order of `sets`), the examples of each class and the number each class was to get.
 */
function planSets(sets, perClass, names, keep = 0) {
  const total = new Map();
  for (const item of sets) {
    for (const key of item.keys) {
      total.set(key, (total.get(key) ?? 0) + item.images);
    }
  }
  const nameOf = (key) => (names.get(key) ?? key).toLowerCase();
  const order = [...total.keys()].sort((a, b) => total.get(a) - total.get(b) || compareTexts(nameOf(a), nameOf(b)) || compareTexts(a, b));
  const place = new Map(order.map((key, index) => [key, index]));
  const left = sets.map((item) => item.images);
  const taken = sets.map((item) => (item.keys.length === 0 ? Math.min(perClass, item.images) : 0));  // No object: drawn apart
  const have = new Map(order.map((key) => [key, 0]));
  const target = new Map(order.map((key) => [key, examplesOf(total.get(key), perClass, keep)]));
  for (const current of order) {
    while (have.get(current) < target.get(current)) {
      let best = -1;
      let bestCost = null;
      sets.forEach((item, index) => {
        if (left[index] <= 0 || !item.keys.includes(current)) {
          return;
        }
        const others = item.keys.filter((key) => key !== current);
        const full = others.filter((key) => have.get(key) >= target.get(key)).length;
        const cost = [full, full - others.length, ...item.keys.map((key) => place.get(key)).sort((a, b) => a - b)];
        if (best < 0 || compareLists(cost, bestCost) < 0) {
          best = index;
          bestCost = cost;
        }
      });
      if (best < 0) {
        break;
      }
      const wanting = sets[best].keys.filter((key) => have.get(key) < target.get(key)).map((key) => target.get(key) - have.get(key));
      const step = Math.min(left[best], ...wanting);
      left[best] -= step;
      taken[best] += step;
      for (const key of sets[best].keys) {
        have.set(key, have.get(key) + step);
      }
    }
  }
  return { taken, have, target };
}

/**
 * Give how many images of a class teach, keeping a margin above the floor of the measure (`reference_split.examples_of`).
 * @param {number} images - the images of the class that can teach.
 * @param {number} perClass - the examples per class asked.
 * @param {number} keep - the images to keep to measure when the class can spare them (0: no margin).
 * @returns {number} `perClass` (or every image when fewer) when that leaves `keep` to measure or the class cannot keep
 *   `MEASURE_FLOOR` anyway; else the images beyond `keep`, never fewer than `LEAST_EXAMPLES` (nor than `perClass`).
 */
export function examplesOf(images, perClass, keep) {
  const asked = Math.min(perClass, images);
  const least = Math.min(perClass, LEAST_EXAMPLES);
  if (keep <= 0 || images - asked >= keep || images - least < MEASURE_FLOOR) {
    return asked;
  }
  return Math.min(asked, Math.max(least, images - keep));
}

/**
 * Split the images of each class between teaching and measuring.
 * @param {Array<{key: string, name: string, images: number, kept?: number}>} totals - the labelled images of each class;
 *   `kept` of them were kept to measure by the export they come from: they measure whatever the purpose.
 * @param {string} purpose - `teach_some`, `measure_all` or `teach_all`.
 * @param {number} perClass - images per class that teach, for `teach_some`.
 * @param {number} [limit] - the images the import labels, when an image can have several classes (boxes): the sum
 *   of the images of each class counts an image once per class, so the totals are capped to it.
 * @param {Set<string>|null} [teachKeys] - with `teach_some`, the keys of the only classes whose images can teach (the
 *   Normal class of an anomaly project: the model learns from Normal images only); the others keep all their images
 *   to measure. Null lets every class teach.
 * @param {Array<{keys: string[], images: number}>|null} [sets] - where an image can show several classes: the images
 *   of each set of classes (`totals` then counts the images that show each class); the split is `planSets`, and
 *   `limit` is not needed. Null for an import with one class per image.
 * @param {number} [keep] - the images each class keeps to measure when it can spare them (`examplesOf`; 0: no margin).
 * @returns {{rows: Array<{key: string, name: string, taught: number, reference: number, lowered?: boolean}>, taught: number,
 *   reference: number}} the counts per class and in all; a class with fewer images than `perClass` teaches with all of
 *   them; `lowered` marks a class that teaches with fewer than asked to keep `keep` to measure.
 */
export function splitCounts(totals, purpose, perClass, limit = Infinity, teachKeys = null, sets = null, keep = 0) {
  if (sets !== null) {
    const all = sets.reduce((sum, item) => sum + item.images, 0);
    if (purpose !== "teach_some") {
      const every = purpose === "teach_all";
      const rows = totals.map((item) => ({ key: item.key, name: item.name, taught: every ? item.images : 0, reference: every ? 0 : item.images }));
      return { rows, taught: every ? all : 0, reference: every ? 0 : all };
    }
    const plan = planSets(sets, perClass, new Map(totals.map((item) => [item.key, item.name])), keep);
    const rows = totals.map((item) => {
      const taught = plan.have.get(item.key) ?? 0;
      const lowered = (plan.target.get(item.key) ?? 0) < Math.min(perClass, item.images);  // fewer, to keep the margin
      return { key: item.key, name: item.name, taught, reference: item.images - taught, lowered };
    });
    const taught = plan.taken.reduce((sum, count) => sum + count, 0);
    return { rows, taught, reference: all - taught };
  }
  const rows = totals.map((item) => {
    const only = purpose === "teach_some" && teachKeys !== null && !teachKeys.has(item.key);
    const free = item.images - (item.kept ?? 0);
    const taught = purpose === "teach_all" ? free : purpose === "measure_all" || only ? 0 : examplesOf(free, perClass, keep);
    const lowered = purpose === "teach_some" && !only && taught < Math.min(perClass, free);  // fewer, to keep the margin
    return { key: item.key, name: item.name, taught, reference: item.images - taught, lowered };
  });
  const all = Math.min(limit, rows.reduce((sum, row) => sum + row.taught + row.reference, 0));
  const reference = Math.min(all, rows.reduce((sum, row) => sum + row.reference, 0));  // the sum of the "Measure" column, so the line agrees with the table
  return { rows, taught: all - reference, reference };
}

/**
 * Pick the note under the choices.
 * @param {string} purpose - the purpose chosen.
 * @param {boolean} keepsNone - true when the number picked leaves nothing to measure.
 * @param {number} perClass - the examples per class picked: at 1 there is nothing left to lower.
 * @param {boolean} [keptSome=false] - true when the import already keeps some images to measure.
 * @returns {string} the text of the note.
 */
export function purposeNote(purpose, keepsNone, perClass, keptSome = false) {
  if (purpose === "teach_all") {
    return t(keptSome ? "ui.labeled.purpose.teach_all.warning_kept" : "ui.labeled.purpose.teach_all.warning");
  }
  if (keepsNone) {
    return t(perClass <= 1 ? "ui.labeled.purpose.keep_none_one" : "ui.labeled.purpose.keep_none");
  }
  return t("ui.labeled.purpose.hidden_note");
}

/**
 * Name the classes that keep fewer images to measure than the margin asks.
 * @param {Array<{name: string, reference: number}>} rows - the split of each class (`splitCounts`).
 * @param {string} purpose - the purpose chosen: teaching from all keeps nothing to measure, so nothing is short.
 * @param {number} keep - the images each class should keep to measure (0: no note).
 * @returns {string} the note, or "" when no class is short.
 */
export function shortNote(rows, purpose, keep) {
  const short = keep > 0 && purpose !== "teach_all" ? rows.filter((row) => row.reference < keep) : [];
  if (short.length === 0) {
    return "";
  }
  const named = short.map((row) => `${row.name} (${formatNumber(row.reference)})`);
  const shown = named.length > SHORT_SHOWN ? [...named.slice(0, SHORT_SHOWN), t("ui.labeled.purpose.short_more", { count: named.length - SHORT_SHOWN })] : named;
  const fewest = Math.min(...short.map((row) => row.reference));
  const below = fewest < MEASURE_FLOOR;
  return t(below ? "ui.labeled.purpose.short" : "ui.labeled.purpose.short_margin", {
    classes: formatList(shown),
    floor: formatNumber(MEASURE_FLOOR),
    keep: formatNumber(keep),
    more: formatNumber((below ? MEASURE_FLOOR : keep) - fewest),
  });
}

/**
 * Write the texts and the counts for the current choice.
 * @param {Object} c - the choice, the counts and the elements of the chooser.
 */
function paintPurpose(c) {
  const { anomaly, purpose, legend, cards, numberLabel, numberField, note, margin, short, total } = c;
  const { head, rows, table, scroll } = c;
  legend.textContent = t("ui.labeled.purpose.title");
  for (const card of cards) {
    card.title.textContent = t(TITLE[card.value]);
    card.input.setAttribute("aria-label", t(TITLE[card.value]));
    card.help.textContent = t(anomaly && card.value === "teach_some" ? "ui.labeled.purpose.teach_some.help_anomaly" : HELP[card.value]);
  }
  numberLabel.textContent = t(anomaly ? "ui.labeled.purpose.per_class_normal" : "ui.labeled.purpose.per_class");
  numberField.hidden = purpose !== "teach_some";
  const split = splitCounts(c.totals, purpose, c.perClass, c.limit, c.teachKeys, c.sets, c.keep);
  const keepsNone = purpose === "teach_some" && split.reference === 0 && split.taught > 0;  // the number picked leaves nothing to measure
  note.textContent = purposeNote(purpose, keepsNone, c.perClass, c.totals.some((item) => (item.kept ?? 0) > 0));
  short.textContent = keepsNone ? "" : shortNote(split.rows, purpose, c.keep);  // "nothing is kept" already says it
  short.hidden = short.textContent === "";
  margin.hidden = keepsNone || !split.rows.some((row) => row.lowered);
  margin.textContent = t("ui.labeled.purpose.margin", { keep: formatNumber(c.keep) });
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

/**
 * Create the question.
 * @param {Object} options - how it works.
 * @param {Function} options.onChange - called after the person changes the purpose or the number per class.
 * @param {boolean} [options.anomaly=false] - the project is of the anomaly type: only Normal images teach, so the number
 *   is of Normal images and the texts say that every Defect image is kept to measure.
 * @param {number} [options.keep=0] - the images each class keeps to measure when it can spare them (`examplesOf`):
 *   classes that keep fewer are named in a note. 0 leaves the split as asked and shows no note.
 * @returns {Object} the chooser: `element`, `values()` (`{purpose, per_class}` for the request), `paint(totals, limit,
 *   teachKeys, sets)` (show the counts of the classes of the import; `limit` caps the totals to the images labelled,
 *   `teachKeys` are the classes that can teach, `sets` the images of each set of classes where an image can show
 *   several), `hide(hidden)` and `refresh()` (texts again).
 */
export function createPurposeChooser({ onChange, anomaly = false, keep = 0 }) {
  const c = { anomaly, keep, purpose: PURPOSES[0], perClass: DEFAULT_PER_CLASS };
  Object.assign(c, { totals: [], limit: Infinity, teachKeys: null, sets: null });
  const legend = el("legend", { class: "field-label" });
  const cards = PURPOSES.map((value) => {
    const input = el("input", { type: "radio", name: "labeled-purpose", id: `labeled-purpose-${value}`, value });
    input.checked = c.purpose === value;
    input.addEventListener("change", () => {
      c.purpose = value;
      c.chosen = true;
      paintPurpose(c);
      onChange();
    });
    const title = el("span", { class: "purpose-title" });
    const help = el("span", { class: "purpose-help muted" });
    return { value, input, title, help, label: el("label", { class: "purpose-card", for: input.id }, input, el("span", { class: "purpose-text" }, title, help)) };
  });
  const number = el("select", { class: "input", id: "labeled-per-class" }, ...PER_CLASS_CHOICES.map((value) => el("option", { value: String(value), text: formatNumber(value) })));
  number.value = String(c.perClass);
  number.addEventListener("change", () => {
    c.perClass = Number(number.value);
    paintPurpose(c);
    onChange();
  });
  const numberLabel = el("label", { class: "field-label", for: "labeled-per-class" });
  const numberField = el("div", { class: "field purpose-number" }, numberLabel, number);
  const note = el("p", { class: "muted purpose-note" });
  const margin = el("p", { class: "muted purpose-note purpose-margin", hidden: true });
  const short = el("p", { class: "notice-inline purpose-short", hidden: true });
  const total = el("p", { class: "purpose-total", role: "status" });
  const head = el("tr", {}, ...["class", "taught", "reference"].map((key) => el("th", { scope: "col", "data-col": key })));
  const rows = el("tbody");
  const table = el("table", { class: "table purpose-table" }, el("thead", {}, head), rows);
  const scroll = el("div", { class: "table-frame" }, table);
  const element = el("fieldset", { class: "purpose" }, legend, el("div", { class: "purpose-cards" }, ...cards.map((card) => card.label)), numberField, note, margin, short, total, scroll);

  Object.assign(c, { legend, cards, numberLabel, numberField, note, margin, short, total, head, rows, table, scroll });
  paintPurpose(c);
  return {
    element,
    values: () => ({ purpose: c.purpose, per_class: c.perClass }),
    /**
     * Show the counts of the classes of the import.
     * @param {Array<{key: string, name: string, images: number}>} next - the labelled images of each class.
     * @param {number} [cap] - the images the import labels, to cap the totals (an image with boxes of two classes is one).
     * @param {Set<string>|null} [only] - the keys of the only classes whose images can teach (null: every class).
     * @param {Array<{keys: string[], images: number}>|null} [shown] - where an image can show several classes, the
     *   images of each set of classes (`splitCounts`).
     */
    paint(next, cap = Infinity, only = null, shown = null) {
      Object.assign(c, { totals: next, limit: cap, teachKeys: only, sets: shown });
      if (!c.chosen) {  // an import that keeps some images to measure already is taught from all but those
        c.purpose = next.some((item) => (item.kept ?? 0) > 0) ? "teach_all" : PURPOSES[0];
        for (const card of cards) {
          card.input.checked = card.value === c.purpose;
        }
      }
      paintPurpose(c);
    },
    /**
     * Show or hide the whole question (nothing to ask when no image gets a class).
     * @param {boolean} hidden - true to hide it.
     */
    hide(hidden) {
      element.hidden = hidden;
    },
    refresh: () => paintPurpose(c),
  };
}
