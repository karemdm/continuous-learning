/**
 * The strip above the image of the box Label screen: the state and count of the boxes, the selected box, the suggested box with its answers, the brush of Correct and the image kept to measure.
 * @module components/boxes/box-strip
 */

import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { readSetting } from "../../shell/store.js";
import { classSwatch } from "../class-chip.js";
import { SIZE_MAX, SIZE_MIN, sizeOfSlider, SLIDER_STEPS, sliderOfSize } from "../shapes/mask-pixels.js";
import { KIND_WORDS } from "../shapes/mask-review.js";
import { positionText } from "../label/label-queue.js";
import { addScore, suggestionChip } from "../provenance-chip.js";
import { answerSuggestion } from "./box-answers.js";
import { copiedText, paintCopy } from "./box-copy.js";
import { paintCopyPick } from "./box-copy-pick.js";
import { undoTarget } from "./box-marks.js";
import { currentState, paintCurrent } from "./box-paint.js";

const CHECK_NOTE = "check";  // `data-kind` of the line under the strip that explains a flagged box

/**
 * Say what is known about the image: Not labeled (nothing marked), Has boxes, Complete, or No object
 * (marked complete with no box), the words of the Labeled filters.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {Object} state - the state of the image.
 * @returns {{key: string, icon: string}} the text key and the icon.
 */
export function imageState(s, state) {
  if (state.complete) {
    return { key: state.boxes.length > 0 ? "ui.boxes.state.complete" : "ui.status.no_object", icon: "check" };
  }
  if (state.boxes.length > 0) {
    return { key: "ui.boxes.state.boxes", icon: s.shaped ? "polygon" : "box" };
  }
  return { key: "ui.boxes.state.not_labeled", icon: "question" };
}

/**
 * Give the one-time hint on how to draw the first boxes of a project (it is gone after the first drawn box).
 * A segmentation type has none: the band under the image already tells the keys of the tool in hand.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {Object|undefined} current - the class a new box gets.
 * @param {boolean} [first=false] - true on an image with no box yet: the short sentence that stays on a narrow strip.
 * @returns {HTMLElement|null} the hint, or null once it was seen.
 */
export function firstBoxHint(s, current, first = false) {
  if (s.shaped || readSetting(s.hintKey) === "seen") {
    return null;
  }
  return first ? el("span", { class: "muted current-how current-first", text: s.say("ui.boxes.hint_first") }) : el("span", { class: "muted current-how", text: s.say("ui.boxes.hint", { name: current?.name ?? "" }) });
}

/**
 * Tell which class the next box gets, with the chip of the class, so it is never a surprise.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {Object|undefined} current - the class a new box gets.
 * @returns {HTMLElement|null} the line, or null when the project has no class yet.
 */
function newBoxClass(s, current) {
  if (!current) {
    return null;
  }
  return el(
    "span",
    { class: "muted current-how current-new" },
    el("span", { text: s.say("ui.boxes.new_gets") }),
    el("span", { class: "class-chip current-chip", style: `--c: ${current.color}` }, classSwatch(current), el("span", { class: "class-chip-name", text: current.name })),
  );
}

/**
 * Write the line that tells the keys of the image to a screen reader: the keys of the suggestion while one is
 * selected (A or Enter accept, E correct, X reject), the keys of the pen with the brush or the eraser, the keys of
 * drawing the rest of the time.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function paintCanvasKeys(s) {
  if (s.canvasKeys) {
    const penning = s.shaped && s.editor?.brush.active();
    const key = s.review?.active() === true ? "ui.boxes.review_keys" : penning ? "ui.shapes.pen_keys" : "ui.boxes.canvas_keys";
    s.canvasKeys.textContent = s.say(key);
  }
}

/**
 * Draw the strip above the image: the state and count, the selected box, the suggested box with its answers, or the
 * image kept to measure.
 * @param {Object} s - the state of the screen (`createState`).
 */
export function paintStrip(s) {
  const image = s.queue.current();
  const holder = s.q("#label-current");
  holder.dataset.review = "no";  // "yes" while the strip is the one of a suggested box or of an image kept to measure
  const box = s.editor.selected();
  const item = box ? s.byId.get(box.class_id) : null;
  holder.classList.toggle("is-labeled", Boolean(item));
  holder.style.setProperty("--c", item ? item.color : "transparent");
  const several = s.editor.selectedIds().length > 1;
  s.q("#label-clear").disabled = box === null && !several && !s.review.active();
  const confirms = s.check?.confirms.length ?? 0;  // "Check labels": Undo takes back the last confirm
  s.q("#label-undo").disabled = confirms === 0 && (!image || undoTarget(s) === null);
  s.redo.disabled = !image || !(s.session.canRedo(image.id) || s.review.canRedoEdit());
  s.draw?.setClass(s.byId.get(s.currentId) ?? null);
  s.draw?.update({ canUndo: !s.q("#label-undo").disabled, complete: Boolean(currentState(s)?.complete), selected: box !== null });
  const count = s.shapes.count();
  const held = heldPieces(s, image);
  paintCheckNote(s, box || !image || (held && !s.review.revealed(image.id)) ? null : s.review.selected());
  paintCopy(s);  // the button of the bar and the line that says a copy is not saved yet
  paintCopyPick(s);
  paintCanvasKeys(s);
  if (!image) {
    holder.replaceChildren();
    s.info.update(null);
    return;
  }
  s.info.update({
    image,
    name: image.name,
    size: t("ui.data.lightbox.dimensions", { width: formatNumber(image.width), height: formatNumber(image.height) }),
    position: positionText(s.filter, s.queue.index(), s.queue.state().total),
    item: null,
    boxes: currentState(s) ? s.say("ui.boxes.count", { count }) : "",  // nothing while the label is read, as the strip
    term: s.shaped ? "ui.shapes.info.boxes" : "ui.boxes.info.boxes",
    how: "",
    copied: copiedText(s, image),
    hasReference: Boolean(image.reference),
    rejected: rejectedRows(s, currentState(s)),
  });
  if (several) {
    holder.replaceChildren(
      el("span", { class: "current-state", text: s.say("ui.boxes.selected_many", { count: s.editor.selectedIds().length }) }),
      el("span", { class: "muted current-how current-selected", text: s.say("ui.boxes.selected_many_keys"), title: s.say("ui.boxes.selected_many_keys") }),
    );
    return;
  }
  if (box) {
    holder.replaceChildren(
      el("span", { class: "current-state", text: s.say("ui.boxes.selected") }),
      // the class only: the side panel already lists the size and the source of the shape
      el("span", { class: "class-chip current-chip", style: `--c: ${item?.color ?? "transparent"}` }, item ? classSwatch(item) : null, el("span", { class: "class-chip-name", text: item?.name ?? box.class_id })),
      // the arrows move the selected shape, so the strip says how to leave it and change image
      el("span", { class: "muted current-how current-selected", text: t("ui.boxes.selected_keys"), title: t("ui.boxes.selected_keys") }),
    );
    return;
  }
  const guess = s.review.selected();
  if (held && !s.review.revealed(image.id)) {
    holder.dataset.review = "yes";
    holder.replaceChildren(...held);
    return;
  }
  if (guess) {
    holder.dataset.review = "yes";
    holder.replaceChildren(...(held ? [held[0]] : []), ...reviewStrip(s, guess, held !== null));
    return;
  }
  const current = s.byId.get(s.currentId);
  const state = currentState(s);
  if (!state) {
    holder.replaceChildren();  // the label is still being read: no count yet, rather than a wrong "No boxes"
    return;
  }
  const known = imageState(s, state);
  const word = el("span", { class: "box-state" }, icon(known.icon), el("span", { text: s.say(known.key) }));
  if (count === 0) {
    // the state says it: Not labeled, or No object; an image with nothing to find is marked with Mark
    // complete (Ctrl+Enter), the one button for it
    holder.replaceChildren(...[word, state.complete ? null : firstBoxHint(s, current, true), state.complete ? null : newBoxClass(s, current)].filter(Boolean));
    return;
  }
  // the how-to is for the first boxes of a project; after the first drawn box it lives in the `?` dialog
  holder.replaceChildren(...[word, el("span", { class: "current-state", text: s.say("ui.boxes.count", { count }) }), firstBoxHint(s, current)].filter(Boolean));
}

/**
 * Say on its own line under the strip why a flagged box is there (the image marked as empty in which the model
 * found something), at any width; the line goes away when another box or image is on screen.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {Object|null} guess - the suggested box that is selected, or null when none is shown.
 */
export function paintCheckNote(s, guess) {
  const note = s.q("#label-note");
  if (guess?.check) {
    note.hidden = false;
    note.dataset.kind = CHECK_NOTE;
    note.replaceChildren(el("span", { text: t("ui.boxreview.check_note") }));
  } else if (note.dataset.kind === CHECK_NOTE) {
    note.hidden = true;
    delete note.dataset.kind;
  }
}

/**
 * Build the brush of Correct for a suggested mask or region: brush and eraser, the size and a button that gives the
 * pixels back as the model made them.
 * @param {Object} s - the state of the screen (`createState`).
 * @returns {HTMLElement} the group of tools.
 */
export function fixTools(s) {
  const brush = s.review.brush();
  const words = { brush: ["ui.maskreview.fix.brush", "ui.maskreview.fix.brush_key"], eraser: ["ui.maskreview.fix.eraser", "ui.maskreview.fix.eraser_key"] };
  const tools = Object.keys(words).map((tool) => el("button", { type: "button", class: "segmented-btn", "data-fix": tool, text: t(words[tool][0]), title: t(words[tool][1]), "aria-pressed": String(brush.tool() === tool), onclick: () => brush.setTool(tool) }));
  const value = el("span", { class: "fix-size-value", text: t("ui.brush.size_value", { size: formatNumber(brush.size()) }) });
  const slider = el("input", { type: "range", class: "fix-size", min: "0", max: String(SLIDER_STEPS), step: "1", value: String(sliderOfSize(brush.size())), "aria-label": t("ui.maskreview.fix.size"), title: t("ui.maskreview.fix.size_hint"), "aria-valuemin": String(SIZE_MIN), "aria-valuemax": String(SIZE_MAX) });
  slider.addEventListener("input", () => {
    brush.setSize(sizeOfSlider(Number(slider.value)));
    value.textContent = t("ui.brush.size_value", { size: formatNumber(brush.size()) });
  });
  const restore = el("button", { type: "button", class: "btn btn-secondary btn-sm", "data-fix": "restore", text: t("ui.maskreview.fix.restore"), title: t("ui.maskreview.fix.restore_hint"), onclick: () => brush.restore() });
  restore.disabled = !brush.touched();
  return el(
    "span",
    { class: "fix-tools", role: "group", "aria-label": t("ui.maskreview.fix.group") },
    el("span", { class: "segmented fix-modes" }, ...tools),
    slider,
    value,
    restore,
    ...(brush.reduced() ? [el("span", { class: "muted fix-reduced", text: t("ui.brush.reduced") })] : []),
  );
}

/**
 * Build the strip of the suggested box that is selected: its place in the list, its chip with the model score beside
 * the level ("—" for the hard masks of a version without scores; none on an image kept to measure) and the answers.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {Object} guess - the suggested box.
 * @param {boolean} [held=false] - the image is kept to measure: its score is never shown.
 * @returns {HTMLElement[]} the parts of the strip.
 */
export function reviewStrip(s, guess, held = false) {
  const look = s.review.look(guess);
  const editing = s.review.editing();
  const hard = s.shaped && !s.review.scored();
  return [
    el("span", { class: "current-state", text: t(s.shaped ? "ui.maskreview.position" : "ui.boxreview.position", { kind: s.shaped ? t(KIND_WORDS[guess.kind]) : "", index: formatNumber(s.review.index() + 1), total: formatNumber(s.review.count()) }) }),
    addScore(suggestionChip(s.byId.get(look.classId) ?? null, guess.level), held ? null : { value: hard ? null : (guess.score ?? null) }),
    el(
      "span",
      { class: "answer-buttons", role: "group", "aria-label": t("ui.review.answers") },
      el("button", { type: "button", class: "btn btn-primary", text: t("ui.review.accept"), title: t("ui.review.accept_key"), onclick: () => answerSuggestion(s, false) }),
      el("button", { type: "button", class: "btn btn-secondary", text: t("ui.boxreview.correct"), title: t(s.shaped ? "ui.maskreview.correct_key" : "ui.boxreview.correct_key"), "aria-pressed": String(editing), onclick: () => s.review.setEditing(!editing) }),
      el("button", { type: "button", class: "btn btn-secondary", text: t("ui.review.reject"), title: t("ui.review.reject_key"), onclick: () => answerSuggestion(s, true) }),
    ),
    ...(s.shaped && editing ? [fixTools(s)] : []),
    el("span", { class: editing ? "muted current-how current-editing" : "muted current-how", text: t(editing ? (s.shaped ? "ui.maskreview.editing" : "ui.boxreview.editing") : (s.shaped ? "ui.maskreview.hint" : "ui.boxreview.hint")), title: t(editing ? (s.shaped ? "ui.maskreview.editing" : "ui.boxreview.editing") : (s.shaped ? "ui.maskreview.hint" : "ui.boxreview.hint")) }),
  ];
}

/**
 * Show the suggested boxes of an image kept to measure, on the person's request.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {string} imageId - the image.
 * @returns {Promise<void>} resolves when the suggestions are drawn.
 */
async function revealHeld(s, imageId) {
  await s.review.reveal(imageId);
  paintCurrent(s);
}

/**
 * Build the parts of the strip for an image kept to measure while the review includes it: an amber chip (its title
 * says why), the line "Saving boxes takes it out of the measure" and, until the person asks, "Show suggestions"
 * (no suggested box is drawn on it, so a blind label stays possible).
 * @param {Object} s - the state of the screen (`createState`).
 * @param {Object|null} image - the image on screen, or null.
 * @returns {HTMLElement[]|null} the chip first, then the line and the button; null when the image is not kept to measure.
 */
export function heldPieces(s, image) {
  if (!(image && s.includeHeld && image.reference && !image.reference.seen)) {
    return null;
  }
  const chip = el("span", { class: "chip chip-warn held-chip", title: t("ui.boxreview.held_strip") }, el("span", { class: "held-icon", "aria-hidden": "true" }, icon("warning")), el("span", { text: t("ui.boxreview.held_chip") }));
  if (s.review.revealed(image.id)) {
    return [chip];
  }
  const reveal = el("button", { type: "button", class: "btn btn-secondary btn-sm held-show", text: t("ui.boxreview.show_held"), onclick: () => revealHeld(s, image.id) });
  return [chip, el("span", { class: "muted held-text", text: t("ui.boxreview.held_note") }), reveal];
}

/**
 * Group the rejected boxes of an image that still weigh by class, for Info > Rejected.
 * @param {Object} s - the state of the screen (`createState`).
 * @param {Object|null} state - the state of the image.
 * @returns {Array<{item: Object, model: number|null, at: string|null, count: number}>} one row per class, in the
 *   order of its first rejection; the model and date are those of its newest one.
 */
export function rejectedRows(s, state) {
  const rows = new Map();
  for (const row of state?.rejected ?? []) {
    if (row.forgotten_at || !s.byId.has(row.class_id)) {
      continue;
    }
    const known = rows.get(row.class_id);
    rows.set(row.class_id, { item: s.byId.get(row.class_id), model: row.model, at: row.at, count: (known?.count ?? 0) + 1 });
  }
  return [...rows.values()];
}
