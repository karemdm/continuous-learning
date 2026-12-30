/**
 * The Info tab of the Label workspace: the facts about the image on screen (file, size, position in the list,
 * class and how it was set, when its label was checked) as a definition list, and the history of its label (each
 * class it had before, with who replaced it, when and how). The screen gives it texts already formatted, so it only
 * draws. A screen may add the flag of the image (`label-flags.js`) and its tags (`label-tags.js`), the tags drawn
 * again only when another image comes on screen.
 * @module components/label/label-info
 */

import { el } from "../../shell/dom.js";
import { formatDate, formatDay, formatNumber } from "../../shell/format.js";
import { classChip, classSwatch } from "../class-chip.js";
import { t } from "../../shell/i18n.js";
import { DONT_KNOW, addScore, personChip, setSuggestionChip, suggestionChip } from "../provenance-chip.js";

/** The one sentence of why, by side and level (the keys are written out so a text is never left unused). */
const WHY = {
  normal_likely: "ui.learn.why.normal_likely",
  normal_uncertain: "ui.learn.why.normal_uncertain",
  abnormal_likely: "ui.learn.why.abnormal_likely",
  abnormal_uncertain: "ui.learn.why.abnormal_uncertain",
};

/**
 * Build the state of the panel: the option, the facts shown and the elements.
 * @param {Function|null} onForget - called with the class id when the person presses Forget on a rejection.
 * @param {{element: HTMLElement, show: Function}|null} tags - the tag section, or null.
 * @param {{element: HTMLElement, show: Function}|null} flag - the flag section, or null.
 * @param {{show: Function}|null} notes - the notes of the screen (their own tab), told which image is on screen.
 * @returns {Object} the state.
 */
function createState(onForget, tags, flag, notes) {
  const s = { onForget, tags, flag, notes, tagged: undefined, facts: null };
  if (flag) {
    flag.element.hidden = true;  // until an image is on screen
  }
  if (tags) {
    tags.element.hidden = true;  // until an image is on screen
  }
  s.list = el("dl", { class: "info-list" });
  s.empty = el("p", { class: "muted", hidden: true });
  s.near = el("section", { class: "looks-like", hidden: true });
  s.rejectedBlock = el("section", { class: "info-rejected", hidden: true });
  s.history = el("section", { class: "label-history", hidden: true });
  s.element = el("div", { class: "label-info" }, s.list, flag?.element ?? null, tags?.element ?? null, s.rejectedBlock, s.history, s.near, s.empty);
  return s;
}

/**
 * Add one row.
 * @param {Object} s - the state of the panel.
 * @param {string} key - the text key of the term.
 * @param {...(Node|string)} value - what to show.
 */
function row(s, key, ...value) {
  s.list.append(el("dt", { text: t(key) }), el("dd", {}, ...value));
}

/**
 * Give the term and the value of the class row: the classes of an image that can have several ("None of these" for
 * none), else its class, else that it has no label yet.
 * @param {{item: Object|null, set?: HTMLElement[]|null, source?: string, via?: string|null}} facts - the facts shown.
 * @returns {Array} the key of the term, then the nodes or the text of the value.
 */
function classRow(facts) {
  if (facts.set) {
    return ["ui.label.info.classes", ...facts.set];
  }
  return ["ui.label.info.class", facts.item ? personChip(facts.item, { source: facts.source, via: facts.via }) : t("ui.label.queue.unlabeled")];
}

/**
 * Empty every section of the panel.
 * @param {Object} s - the state of the panel.
 */
function clear(s) {
  s.list.replaceChildren();
  s.near.replaceChildren();
  s.near.hidden = true;
  s.history.replaceChildren();
  s.history.hidden = true;
  s.rejectedBlock.replaceChildren();
  s.rejectedBlock.hidden = true;
}

/**
 * Draw the facts (or the empty sentence when there is no image).
 * @param {Object} s - the state of the panel.
 */
function paint(s) {
  const { facts } = s;
  clear(s);
  s.empty.hidden = facts !== null;
  s.empty.textContent = t("ui.label.queue.empty");
  if (facts === null) {
    return;
  }
  row(s, "ui.label.info.file", facts.name);
  if (facts.image?.folder) {
    row(s, "ui.label.info.folder", facts.image.folder);
  }
  row(s, "ui.label.info.size", facts.size);
  row(s, "ui.label.info.position", facts.position);
  if (facts.boxes !== undefined) {
    row(s, facts.term ?? "ui.boxes.info.boxes", facts.boxes);
  } else {
    row(s, ...classRow(facts));
  }
  if (facts.copied) {
    row(s, "ui.boxes.copy.info_term", facts.copied);
  }
  if (facts.how) {
    row(s, "ui.label.info.how", facts.how);
  }
  if (facts.measureOnly) {
    row(s, "ui.label.info.use", t("ui.label.info.measure_only"));
  }
  if (facts.suggestion) {
    paintSuggestion(s, facts.suggestion);
  }
  if (facts.image?.checked_at) {
    row(s, "ui.flags.info_checked", formatDate(facts.image.checked_at));
  }
  if (facts.hasReference) {
    row(s, "ui.label.info.reference", t("ui.label.info.reference_hidden"));
  }
  if (facts.rejected?.length) {
    paintRejected(s, facts.rejected);
  }
  if (facts.history?.length) {
    paintHistory(s, facts.history);
  }
}

/**
 * Make the line of one rejected class, with Forget when the screen offers it.
 * @param {Object} s - the state of the panel.
 * @param {{item: {id: string, name: string, color: string}, model: number|null, at: string|null, count?: number}} item -
 *   the rejection.
 * @returns {HTMLElement} the line.
 */
function rejectedRow(s, item) {
  const { onForget } = s;
  const name = item.count > 1 ? t("ui.label.rejected.count", { name: item.item.name, count: formatNumber(item.count) }) : item.item.name;
  const when = [item.model ? t("ui.label.rejected.from", { model: item.model }) : null, item.at ? formatDay(item.at) : null].filter(Boolean).join(" · ");
  const forget = onForget
    ? el("button", { type: "button", class: "btn btn-ghost btn-sm info-forget", "data-class": item.item.id ?? "", "aria-label": t("ui.label.rejected.forget_label", { name: item.item.name }), title: t("ui.label.rejected.forget_title"), text: t("ui.label.rejected.forget"), onclick: () => onForget(item.item.id) })
    : null;
  return el("li", { class: "info-rejected-row" }, el("span", { class: "info-rejected-class" }, classSwatch(item.item), el("span", { text: name })), el("span", { class: "muted", text: when }), forget);
}

/**
 * List the classes a person rejected on the image, each with Forget (the next suggestion may offer it again).
 * @param {Object} s - the state of the panel.
 * @param {Array<{item: {id: string, name: string, color: string}, model: number|null, at: string|null, count?: number}>} rows -
 *   the live rejections, oldest first; `count` is the rejected boxes of the class on the image (boxes only).
 */
function paintRejected(s, rows) {
  s.rejectedBlock.hidden = false;
  const heading = el("h3", { class: "info-rejected-title", tabindex: "-1", text: t("ui.label.rejected.title") });
  s.rejectedBlock.append(heading, el("ul", { class: "info-rejected-list" }, ...rows.map((item) => rejectedRow(s, item))));
}

/**
 * Add the history of the label, newest first: each line already says what changed, who, when and how.
 * @param {Object} s - the state of the panel.
 * @param {string[]} lines - the lines.
 */
function paintHistory(s, lines) {
  s.history.hidden = false;
  s.history.append(
    el("h3", { class: "label-history-title", text: t("ui.label.history.title") }),
    el("ol", { class: "label-history-list" }, ...lines.map((line) => el("li", { text: line }))),
  );
}

/**
 * Add what an anomaly suggestion looks like and one sentence of why: the side and the level, in words.
 * @param {Object} s - the state of the panel.
 * @param {Object} suggestion - `{item, level}`; the item of the Normal side is the reserved class.
 */
function paintWhy(s, suggestion) {
  const side = suggestion.item.reserved === true ? "normal" : "abnormal";
  const level = suggestion.level === "likely" ? "likely" : "uncertain";
  const why = WHY[`${side}_${level}`];
  s.near.hidden = false;
  s.near.append(
    el("h3", { class: "looks-like-title", text: t("ui.learn.looks_like_side") }),
    el("p", { class: "looks-like-why", text: t(why) }),
  );
}

/**
 * Make one image of the strip "Looks like these".
 * @param {{imageId: string, item: {name: string, color: string}}} example - the labeled image and its class.
 * @returns {HTMLElement} the item.
 */
function nearItem(example) {
  return el(
    "li",
    { class: "looks-like-item", style: `--c: ${example.item.color}` },
    el("img", { class: "looks-like-img", src: `/api/images/${example.imageId}/thumb`, alt: t("ui.learn.looks_like_alt", { name: example.item.name }), loading: "lazy", decoding: "async", draggable: "false" }),
    el("span", { class: "looks-like-class" }, classSwatch(example.item), el("span", { class: "looks-like-name", text: example.item.name })),
  );
}

/**
 * Add the suggestion of a model: the class (or the set) and the level, the second option and the strip "Looks like
 * these".
 * @param {Object} s - the state of the panel.
 * @param {Object} suggestion - `{item, level, anomaly, score, second, model, near: [{imageId, item}]}` (`score` is
 *   the model score beside the level, null on an image kept to measure); with several classes per image `set` is the
 *   suggested classes (a "None of these" stand-in for an empty set) and `second` is null.
 */
function paintSuggestion(s, suggestion) {
  const chip = addScore(suggestion.set
    ? setSuggestionChip(suggestion.set, suggestion.level)
    : suggestionChip(suggestion.item, suggestion.level, "", [], suggestion.anomaly === true), suggestion.score ?? null);
  row(s, "ui.learn.info.suggestion", chip);
  if (suggestion.second && suggestion.level !== DONT_KNOW) {
    row(s, "ui.learn.info.second", classChip(suggestion.second));
  }
  row(s, "ui.learn.info.model", t("ui.learn.info.model_name", { model: suggestion.model }));
  if (suggestion.anomaly === true) {
    paintWhy(s, suggestion);
    return;
  }
  if (suggestion.near.length === 0) {
    return;
  }
  s.near.hidden = false;
  s.near.append(
    el("h3", { class: "looks-like-title", text: t("ui.learn.looks_like") }),
    el("ul", { class: "looks-like-list" }, ...suggestion.near.map(nearItem)),
    el("p", { class: "muted looks-like-note", text: t("ui.learn.looks_like_note") }),
  );
}

/**
 * Show the facts of an image.
 * @param {Object} s - the state of the panel.
 * @param {{name: string, size: string, position: string, item: {name: string, color: string}|null, how: string,
 *   source?: string, via?: string|null,
 *   hasReference: boolean, suggestion?: Object|null, boxes?: string}|null} next - the facts, or null when no image is on
 *   screen. `boxes` (the number of boxes, as text) replaces the class row on a screen of boxes, and `set` (the chips of
 *   the classes of a labeled image that can have several) replaces its value.
 *   `hasReference` only says that the dataset gave the image a label; the answer itself never reaches this screen.
 *   `suggestion` is the guess of a model for an image nobody labeled (see `paintSuggestion`).
 *   `copied` is the sentence that says boxes were copied onto the image from the previous one (and are not saved yet).
 *   `history` is the lines of the history of the label, newest first (see `paintHistory`).
 *   `rejected` is the classes a person rejected on the image (see `paintRejected`).
 *   `measureOnly` says that the label is a defect of an anomaly project: it measures the model and never teaches it.
 *   `image` is the image on screen (its `id`, `tags`, `flag` and `checked_at`), for the flag and tag sections and
 *   the Checked row.
 */
function update(s, next) {
  s.facts = next;
  paint(s);
  const image = next?.image ?? null;
  s.flag?.show(image);
  s.notes?.show(image);
  if (s.tags && image?.id !== s.tagged) {
    s.tagged = image?.id;
    s.tags.element.hidden = image === null;
    s.tags.show(image);
  }
}

/**
 * Write every text of the panel again after a change of the language, the flag and tag sections included.
 * @param {Object} s - the state of the panel.
 */
function retext(s) {
  paint(s);
  s.flag?.refresh?.();
  s.tags?.refresh?.();
}

/**
 * Put the focus on the Forget button of a class, else on the next one, else on the heading of the section.
 * @param {Object} s - the state of the panel.
 * @param {number} index - the place of the row that was forgotten.
 */
function focusRejected(s, index) {
  const buttons = [...s.rejectedBlock.querySelectorAll(".info-forget")];
  (buttons[index] ?? buttons[buttons.length - 1] ?? s.rejectedBlock.querySelector(".info-rejected-title") ?? s.element).focus?.();
}

/**
 * Create the Info panel.
 * @param {Object} [options] - how it works.
 * @param {Function} [options.onForget] - called with the class id when the person presses Forget on a rejection.
 * @param {{element: HTMLElement, show: Function}} [options.tags] - the tags of the image (`labelTagSection`).
 * @param {{element: HTMLElement, show: Function}} [options.flag] - the flag of the image (`labelFlagSection`).
 * @param {{show: Function}} [options.notes] - the notes of the screen (`label-notes.js`), told which image is on screen.
 * @returns {Object} the panel: `element`, `update(facts)`, `refresh()` (texts again) and `focusRejected(index)`.
 */
export function createLabelInfo({ onForget = null, tags = null, flag = null, notes = null } = {}) {
  const s = createState(onForget, tags, flag, notes);
  paint(s);
  return {
    element: s.element,
    update: (next) => update(s, next),
    refresh: () => retext(s),
    focusRejected: (index) => focusRejected(s, index),
  };
}
