/**
 * The Info tab of the Label workspace: the facts about the image on screen (file, size, position in the list,
 * class and how it was set) as a definition list, and the history of its label (each class it had before, with
 * who replaced it, when and how). The screen gives it texts already formatted, so it only draws.
 * @module components/label-info
 */

import { el } from "../shell/dom.js";
import { formatDay, formatNumber } from "../shell/format.js";
import { classChip, classSwatch } from "./class-chip.js";
import { t } from "../shell/i18n.js";
import { DONT_KNOW, personChip, suggestionChip } from "./provenance-chip.js";

/** The one sentence of why, by side and level (the keys are written out so a text is never left unused). */
const WHY = {
  normal_likely: "ui.learn.why.normal_likely",
  normal_uncertain: "ui.learn.why.normal_uncertain",
  abnormal_likely: "ui.learn.why.abnormal_likely",
  abnormal_uncertain: "ui.learn.why.abnormal_uncertain",
};

/**
 * Create the Info panel.
 * @param {Object} [options] - how it works.
 * @param {Function} [options.onForget] - called with the class id when the person presses Forget on a rejection.
 * @returns {Object} the panel: `element`, `update(facts)` and `refresh()` (texts again).
 */
export function createLabelInfo({ onForget = null } = {}) {
  let facts = null;
  const list = el("dl", { class: "info-list" });
  const empty = el("p", { class: "muted", hidden: true });
  const near = el("section", { class: "looks-like", hidden: true });
  const rejectedBlock = el("section", { class: "info-rejected", hidden: true });
  const history = el("section", { class: "label-history", hidden: true });
  const element = el("div", { class: "label-info" }, list, rejectedBlock, history, near, empty);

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
    near.replaceChildren();
    near.hidden = true;
    history.replaceChildren();
    history.hidden = true;
    rejectedBlock.replaceChildren();
    rejectedBlock.hidden = true;
    empty.hidden = facts !== null;
    empty.textContent = t("ui.label.queue.empty");
    if (facts === null) {
      return;
    }
    row("ui.label.info.file", facts.name);
    row("ui.label.info.size", facts.size);
    row("ui.label.info.position", facts.position);
    if (facts.boxes !== undefined) {
      row(facts.term ?? "ui.boxes.info.boxes", facts.boxes);
    } else {
      row(
        "ui.label.info.class",
        facts.item ? personChip(facts.item, { source: facts.source, via: facts.via }) : t("ui.label.queue.unlabeled"),
      );
    }
    if (facts.how) {
      row("ui.label.info.how", facts.how);
    }
    if (facts.suggestion) {
      paintSuggestion(facts.suggestion);
    }
    if (facts.hasReference) {
      row("ui.label.info.reference", t("ui.label.info.reference_hidden"));
    }
    if (facts.rejected?.length) {
      paintRejected(facts.rejected);
    }
    if (facts.history?.length) {
      paintHistory(facts.history);
    }
  }

  /**
   * List the classes a person rejected on the image, each with Forget (the next suggestion may offer it again).
   * @param {Array<{item: {id: string, name: string, color: string}, model: number|null, at: string|null, count?: number}>} rows -
   *   the live rejections, oldest first; `count` is the rejected boxes of the class on the image (boxes only).
   */
  function paintRejected(rows) {
    rejectedBlock.hidden = false;
    const heading = el("h3", { class: "info-rejected-title", tabindex: "-1", text: t("ui.label.rejected.title") });
    const items = rows.map((row) =>
      el(
        "li",
        { class: "info-rejected-row" },
        el("span", { class: "info-rejected-class" }, classSwatch(row.item), el("span", { text: row.count > 1 ? t("ui.label.rejected.count", { name: row.item.name, count: formatNumber(row.count) }) : row.item.name })),
        el("span", { class: "muted", text: [row.model ? t("ui.label.rejected.from", { model: row.model }) : null, row.at ? formatDay(row.at) : null].filter(Boolean).join(" · ") }),
        onForget
          ? el("button", { type: "button", class: "btn btn-ghost btn-sm info-forget", "data-class": row.item.id, "aria-label": t("ui.label.rejected.forget_label", { name: row.item.name }), title: t("ui.label.rejected.forget_title"), text: t("ui.label.rejected.forget"), onclick: () => onForget(row.item.id) })
          : null,
      ),
    );
    rejectedBlock.append(heading, el("ul", { class: "info-rejected-list" }, ...items));
  }

  /**
   * Add the history of the label, newest first: each line already says what changed, who, when and how.
   * @param {string[]} lines - the lines.
   */
  function paintHistory(lines) {
    history.hidden = false;
    history.append(
      el("h3", { class: "label-history-title", text: t("ui.label.history.title") }),
      el("ol", { class: "label-history-list" }, ...lines.map((line) => el("li", { text: line }))),
    );
  }

  /**
   * Add what an anomaly suggestion looks like and one sentence of why: the side and the level, in words.
   * @param {Object} suggestion - `{item, level}`; the item of the Normal side is the reserved class.
   */
  function paintWhy(suggestion) {
    const side = suggestion.item.reserved === true ? "normal" : "abnormal";
    const level = suggestion.level === "likely" ? "likely" : "uncertain";
    const why = WHY[`${side}_${level}`];
    near.hidden = false;
    near.append(
      el("h3", { class: "looks-like-title", text: t("ui.learn.looks_like_side") }),
      el("p", { class: "looks-like-why", text: t(why) }),
    );
  }

  /**
   * Add the suggestion of a model: the class and the level, the second option and the strip "Looks like these".
   * @param {Object} suggestion - `{item, level, anomaly, second, model, near: [{imageId, item}]}`.
   */
  function paintSuggestion(suggestion) {
    row("ui.learn.info.suggestion", suggestionChip(suggestion.item, suggestion.level, "", [], suggestion.anomaly === true));
    if (suggestion.second && suggestion.level !== DONT_KNOW) {
      row("ui.learn.info.second", classChip(suggestion.second));
    }
    row("ui.learn.info.model", t("ui.learn.info.model_name", { model: suggestion.model }));
    if (suggestion.anomaly === true) {
      paintWhy(suggestion);
      return;
    }
    if (suggestion.near.length === 0) {
      return;
    }
    near.hidden = false;
    near.append(
      el("h3", { class: "looks-like-title", text: t("ui.learn.looks_like") }),
      el(
        "ul",
        { class: "looks-like-list" },
        ...suggestion.near.map((example) =>
          el(
            "li",
            { class: "looks-like-item", style: `--c: ${example.item.color}` },
            el("img", { class: "looks-like-img", src: `/api/images/${example.imageId}/thumb`, alt: t("ui.learn.looks_like_alt", { name: example.item.name }), loading: "lazy", decoding: "async", draggable: "false" }),
            el("span", { class: "looks-like-class" }, classSwatch(example.item), el("span", { class: "looks-like-name", text: example.item.name })),
          ),
        ),
      ),
      el("p", { class: "muted looks-like-note", text: t("ui.learn.looks_like_note") }),
    );
  }

  paint();
  return {
    element,
    /**
     * Show the facts of an image.
     * @param {{name: string, size: string, position: string, item: {name: string, color: string}|null, how: string,
     *   source?: string, via?: string|null,
     *   hasReference: boolean, suggestion?: Object|null, boxes?: string}|null} next - the facts, or null when no image is on
     *   screen. `boxes` (the number of boxes, as text) replaces the class row on a screen of boxes.
     *   `hasReference` only says that the dataset gave the image a label; the answer itself never reaches this screen.
     *   `suggestion` is the guess of a model for an image nobody labeled (see `paintSuggestion`).
     *   `history` is the lines of the history of the label, newest first (see `paintHistory`).
     *   `rejected` is the classes a person rejected on the image (see `paintRejected`).
     */
    update(next) {
      facts = next;
      paint();
    },
    refresh: paint,
    /**
     * Put the focus on the Forget button of a class, else on the next one, else on the heading of the section.
     * @param {number} index - the place of the row that was forgotten.
     */
    focusRejected(index) {
      const buttons = [...rejectedBlock.querySelectorAll(".info-forget")];
      (buttons[index] ?? buttons[buttons.length - 1] ?? rejectedBlock.querySelector(".info-rejected-title") ?? element).focus?.();
    },
  };
}
