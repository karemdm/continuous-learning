/**
 * The tiles of the image grid: one box per image (its thumbnail, check, name, class chip, suggestion, reference tag
 * and marks), a placeholder box for a position whose page is not read yet, and the words a screen reader hears.
 * @module components/grid/grid-cells
 */

import { el } from "../../shell/dom.js";
import { videoFrameText } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { wordsFor } from "../shapes/shape-words.js";
import { stateHint, stateIcon, stateOf, stateText } from "../status-mark.js";
import { isNoneOfThese, miniSetChips, setText } from "../class-set.js";
import { LEVEL_ICONS, personText, suggestionChip, suggestionText } from "../provenance-chip.js";
import { showOutlineScores } from "./grid-score.js";

const RETRY_MS = 1500;  // how long a thumbnail that failed waits before it is asked once more

/**
 * Build the chip of a type of boxes: the state and the number of boxes, as in the Label queue, and the icon of the
 * level of a suggestion that waits for an answer with the number of suggested objects, which the outlines write
 * when they are read (dashed, like the suggested boxes on the picture; dotted for Don't know). The outlines on
 * the picture say the classes, in their colours, for the labels and the suggestions alike. Its tooltip also gives the
 * model scores of the suggestions once the outlines are read (`grid-score.js`).
 * @param {Object} image - the image, with its `status`, `boxes` and `suggestion`.
 * @param {string} state - its state (`stateOf`).
 * @param {{level: string, said: string}|null} guess - the level of its suggestion and the words that say it, or
 *   null when none waits for an answer.
 * @param {boolean} shaped - the annotation type is made of polygons and masks.
 * @returns {HTMLElement} the chip.
 */
function marksChip(image, state, guess, shaped) {
  const marked = state !== "to_label";
  const level = guess?.level ?? null;
  const said = [marked ? stateHint(image, wordsFor(shaped)) : "", guess?.said ?? ""].filter(Boolean).join(" · ");
  return el(
    "span",
    { class: `thumb-marks${level ? ` is-suggested is-${level}` : ""}`, title: said, "data-said": said },
    marked ? stateIcon(state) : null,
    marked ? el("span", { class: "thumb-marks-boxes", "aria-hidden": "true", text: String(image.boxes ?? 0) }) : null,  // a count chip: the outlines on the picture say the kind
    level ? el("span", { class: "suggest-icon", "aria-hidden": "true" }, icon(LEVEL_ICONS[level])) : null,
    level ? el("span", { class: "thumb-marks-guesses", "aria-hidden": "true" }) : null,  // the outlines count them
    el("span", { class: "sr-only", text: said }),
  );
}

/**
 * Draw (or remove) the class chip of a box: the class colour and name of a labelled image.
 * @param {HTMLElement} cell - the list item.
 * @param {Object} image - the image, with its `label` (or null).
 * @param {Map<string, {name: string, color: string}>} classes - the classes by id.
 * @param {boolean} shaped - the annotation type shown is made of polygons and masks (segmentation).
 */
export function paintClass(cell, image, classes, shaped) {
  const none = isNoneOfThese(image);
  const item = image.label ? classes.get(image.label.class_id) : undefined;
  cell.querySelector(".thumb-class")?.remove();
  cell.querySelector(".thumb-reference")?.remove();
  cell.querySelector(".thumb-suggest")?.remove();
  cell.querySelector(".thumb-marks")?.remove();
  const reference = item === undefined && !none && image.reference && !image.reference.seen ? image.reference : null;
  // an image kept to measure only has the Reference tag and the dashed frame: its class and level stay hidden
  const guess = item === undefined && !none && reference === null && image.suggestion?.level ? image.suggestion : null;
  cell.classList.toggle("has-suggestion", guess !== null || (reference !== null && Boolean(image.suggestion)));
  cell.classList.toggle("is-reference", reference !== null);
  cell.classList.toggle("is-labeled", item !== undefined || none);
  cell.style.setProperty("--c", item ? item.color : "transparent");
  const said = setText(image, classes) || (item ? personText(item, image.label.source) : "");
  cell.querySelector(".thumb-img").alt = said ? `${image.name}, ${said}` : image.name;
  if (item || none) {
    cell.append(el("span", { class: "thumb-class" }, ...miniSetChips(image, classes)));
  }
  const guessed = guess && guess.level !== "dont_know" ? (classes.get(guess.class_id) ?? null) : null;
  const rejected = (guess?.rejected ?? []).map((id) => classes.get(id)).filter(Boolean);
  const guessSaid = guess ? suggestionText(guessed, guess.level, rejected) : "";
  const state = stateOf(image);  // a type of boxes: the same mark as the Label queue
  const marked = state !== "to_label";
  const boxGuess = guess !== null && image.status != null;  // a type of boxes: the guess joins the marks chip
  cell.classList.toggle("has-marks", marked || boxGuess);
  if (marked || boxGuess) {
    cell.append(marksChip(image, state, boxGuess ? { level: guess.level, said: guessSaid } : null, shaped));
    const count = cell.querySelector(".thumb-marks-guesses");
    if (count) {
      count.textContent = cell.dataset.guesses ?? "";  // the outlines counted the suggestions
    }
    showOutlineScores(cell);  // and gave their scores
  } else if (guess) {
    cell.append(el("span", { class: "thumb-suggest" }, suggestionChip(guessed, guess.level, "is-mini", rejected)));
  }
  if (guess) {
    cell.querySelector(".thumb-img").alt = `${image.name}, ${guessSaid}`;
  }
  if (reference) {
    const shown = reference.class_id ? classes.get(reference.class_id) : undefined;
    const text = shown ? t("ui.data.reference.chip", { name: shown.name }) : t("ui.data.reference.badge");
    cell.append(el("span", { class: "thumb-reference", title: text }, icon("lock"), el("span", { class: "thumb-class-name", text })));
  }
}

/**
 * Say what an image is, as its thumbnail does for a screen reader: the class a person gave it, or Kept to measure,
 * or the suggestion of the model, and for a type of boxes its state (Complete, No object, boxes, ...).
 * @param {Object} image - the image as the API gave it.
 * @param {Map<string, {name: string, color: string}>} classes - the classes by id.
 * @param {boolean} shaped - the annotation type shown is made of polygons and masks.
 * @returns {string} the words, for example "church" or "Suggested: church, Likely"; empty for an image nothing is known about.
 */
export function describeImage(image, classes, shaped) {
  const item = image.label ? classes.get(image.label.class_id) : undefined;
  const reference = item === undefined && image.reference && !image.reference.seen ? image.reference : null;
  const guess = item === undefined && reference === null && image.suggestion?.level ? image.suggestion : null;
  const parts = [];
  if (setText(image, classes)) {
    parts.push(setText(image, classes));
  } else if (item) {
    parts.push(personText(item, image.label.source));
  } else if (reference) {
    const shown = reference.class_id ? classes.get(reference.class_id) : undefined;
    parts.push(shown ? t("ui.data.reference.chip", { name: shown.name }) : t("ui.data.reference.badge"));
  } else if (guess) {
    const guessed = guess.level !== "dont_know" ? (classes.get(guess.class_id) ?? null) : null;
    const rejected = (guess.rejected ?? []).map((id) => classes.get(id)).filter(Boolean);
    parts.push(suggestionText(guessed, guess.level, rejected));
  }
  if (stateOf(image) !== "to_label") {
    parts.push(stateText(image, wordsFor(shaped)));
  }
  return parts.join(", ");
}

/**
 * Handle a thumbnail that did not load: ask once more after a moment (a thumbnail still being made, or a request
 * dropped while the grid was redrawn), then mark the box as broken.
 * @param {HTMLImageElement} picture - the thumbnail.
 */
function failPicture(picture) {
  const cell = picture.closest(".thumb");
  if (picture.dataset.retried === undefined && picture.getAttribute("src")) {
    picture.dataset.retried = "1";
    window.setTimeout(() => picture.isConnected && picture.getAttribute("src") && picture.setAttribute("src", picture.getAttribute("src")), RETRY_MS);
    return;
  }
  cell?.classList.remove("is-loading");
  cell?.classList.add("is-broken");
}

/**
 * Build the box of one image. Its picture has its address in `data-src`, not yet in `src`: the grid asks for it
 * once the boxes on screen stop changing.
 * @param {Object} image - the image as the API gave it.
 * @param {number} index - its position in the grid.
 * @param {Map<string, {name: string, color: string}>} classes - the classes by id (for the class chip).
 * @param {boolean} shaped - the annotation type shown is segmentation.
 * @returns {HTMLElement} the list item.
 */
export function buildCell(image, index, classes, shaped) {
  const picture = el("img", {
    class: "thumb-img",
    "data-src": `/api/images/${image.id}/thumb`,  // the grid sets it as the src once the scroll stops (showPictures)
    alt: image.name,
    loading: "lazy",
    decoding: "async",
    draggable: "false",
  });
  picture.addEventListener("load", () => picture.closest(".thumb")?.classList.remove("is-loading"));
  picture.addEventListener("error", () => failPicture(picture));
  const cell = el(
    "li",
    {
      class: "thumb is-loading",  // a neutral placeholder until the picture comes (a large image can take seconds)
      role: "option",
      "aria-selected": "false",
      tabindex: "-1",
      "data-id": image.id,
      "data-index": String(index),
      title: [image.name, videoFrameText(image.video)].filter(Boolean).join("\n"),  // a frame of a video says which
    },
    picture,
    el("span", { class: "thumb-broken", "aria-hidden": "true" }, icon("image")),
    el("span", { class: "thumb-check", "aria-hidden": "true" }, icon("check")),
    el("span", { class: "thumb-name", "aria-hidden": "true", text: image.name }),
  );
  paintClass(cell, image, classes, shaped);
  return cell;
}

/**
 * Mark a box as new.
 * @param {HTMLElement} cell - the box.
 */
export function markCell(cell) {
  cell.classList.add("is-new");
  cell.append(el("span", { class: "thumb-new", text: t("ui.data.grid.new") }));
}


/**
 * Build the box of a position whose image is not read yet: the same size as a tile, so nothing jumps when it comes.
 * @param {number} index - its position in the grid.
 * @returns {HTMLElement} the list item.
 */
export function pendingCell(index) {
  return el("li", { class: "thumb is-pending", role: "option", "aria-selected": "false", "aria-busy": "true", tabindex: "-1", "data-index": String(index) });
}
