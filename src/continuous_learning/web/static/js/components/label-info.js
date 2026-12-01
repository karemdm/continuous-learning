/**
 * The Info tab of the Label workspace: the facts about the image on screen (file, size, position in the list,
 * class and how it was set) as a definition list, and the history of its label (each class it had before, with
 * who replaced it, when and how). The screen gives it texts already formatted, so it only draws.
 * @module components/label-info
 */

import { el } from "../shell/dom.js";
import { classChip, classSwatch } from "./class-chip.js";
import { t } from "../shell/i18n.js";
import { DONT_KNOW, suggestionChip } from "./suggestion-chip.js";

/**
 * Create the Info panel.
 * @returns {Object} the panel: `element`, `update(facts)` and `refresh()` (texts again).
 */
export function createLabelInfo() {
  let facts = null;
  const list = el("dl", { class: "info-list" });
  const empty = el("p", { class: "muted", hidden: true });
  const near = el("section", { class: "looks-like", hidden: true });
  const history = el("section", { class: "label-history", hidden: true });
  const element = el("div", { class: "label-info" }, list, history, near, empty);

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
    empty.hidden = facts !== null;
    empty.textContent = t("ui.label.queue.empty");
    if (facts === null) {
      return;
    }
    row("ui.label.info.file", facts.name);
    row("ui.label.info.size", facts.size);
    row("ui.label.info.position", facts.position);
    if (facts.boxes !== undefined) {
      row("ui.boxes.info.boxes", facts.boxes);
    } else {
      row(
        "ui.label.info.class",
        facts.item ? el("span", { class: "class-chip", style: `--c: ${facts.item.color}` }, classSwatch(facts.item), el("span", { class: "class-chip-name", text: facts.item.name })) : t("ui.label.queue.unlabeled"),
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
    if (facts.history?.length) {
      paintHistory(facts.history);
    }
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
   * Add the suggestion of a model: the class and the level, the second option and the strip "Looks like these".
   * @param {Object} suggestion - `{item, level, second, model, near: [{imageId, item}]}`.
   */
  function paintSuggestion(suggestion) {
    row("ui.learn.info.suggestion", suggestionChip(suggestion.item, suggestion.level));
    if (suggestion.second && suggestion.level !== DONT_KNOW) {
      row("ui.learn.info.second", classChip(suggestion.second));
    }
    row("ui.learn.info.model", t("ui.learn.info.model_name", { model: suggestion.model }));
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
     *   hasReference: boolean, suggestion?: Object|null, boxes?: string}|null} next - the facts, or null when no image is on
     *   screen. `boxes` (the number of boxes, as text) replaces the class row on a screen of boxes.
     *   `hasReference` only says that the dataset gave the image a label; the answer itself never reaches this screen.
     *   `suggestion` is the guess of a model for an image nobody labeled (see `paintSuggestion`).
     *   `history` is the lines of the history of the label, newest first (see `paintHistory`).
     */
    update(next) {
      facts = next;
      paint();
    },
    refresh: paint,
  };
}
