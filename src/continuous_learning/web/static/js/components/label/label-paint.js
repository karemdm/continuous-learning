/**
 * What the Label screen draws: the class names, the save state, the queue, the current label, the held strip and the empty states.
 * @module components/label/label-paint
 */

import { canRetry, errorText } from "../../shell/api.js";
import { sectionHref, setCurrentProject } from "../../shell/current-project.js";
import { el } from "../../shell/dom.js";
import { formatDate, formatNumber, formatZoom } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { keepClassesInRoute, withClassIds } from "../../shell/image-filter.js";
import { ANOMALY } from "../../shell/types.js";
import { showLabelEmpty } from "./label-empty.js";
import { paintGoto } from "./label-goto.js";
import { positionText, queueTitle } from "./label-queue.js";
import { historyLines } from "./label-history.js";
import { canFinishJob, createScopeStrip, finishJob } from "./label-scope.js";
import { classSwatch } from "../class-chip.js";
import { noneChip } from "../class-set.js";
import { DONT_KNOW, personChip, rejectedNote, suggestionChip, suggestionText } from "../provenance-chip.js";
import { emptyList } from "../review/review-empty.js";
import { accept, otherSide, reject, rejectClass, sendToLabel } from "./label-answer.js";
import { isChecking, paintCheck, showCheckEnd } from "./label-check.js";
import { paintNone, setOf } from "./label-multi.js";
import { goToJob, loadSuggestion, openSearch } from "./label-nav.js";
import { checkVersion, chooseReview, readReview, refreshSummary, showWaitingSuggestions } from "./label-review.js";
import { q } from "./label-state.js";

/** The swatch of "None of these" in a suggestion: no class colour. */
const NONE_SWATCH = "#9aa0a6";

/**
 * Say what choosing a class does, for a screen reader and for the tooltip.
 * @param {Object} s - the state of the editor.
 * @param {{id: string, name: string}} item - the class.
 * @param {number} count - images with this class.
 * @param {number} place - its position in the project order.
 * @returns {string} for example "Label as Crack, 12 images, key 3".
 */
export function describeClass(s, item, count, place) {
  const label = s.queue?.current()?.label ?? null;
  let verb = label?.class_id === item.id ? "ui.label.class.current" : label ? "ui.label.class.replace" : "ui.label.class.assign";
  if (s.multi) {
    verb = setOf(s.queue?.current())?.includes(item.id) ? "ui.label.class.remove" : "ui.label.class.add";
  }
  return [t(verb, { name: item.name }), t("ui.picker.images", { count }), place < 9 ? t("ui.label.class.key", { key: place + 1 }) : null].filter(Boolean).join(", ");
}

/**
 * Write the saving / saved / error state.
 * @param {Object} s - the state of the editor.
 * @param {"saving"|"saved"|"error"} state - what the writes are doing.
 * @param {Error} [error] - the error, for "error".
 */
export function paintSave(s, state, error) {
  const box = q(s, "#label-save");
  box.dataset.state = state;
  if (state === "error") {
    box.hidden = false;  // a failed write shows even before an image is on screen
    const text = error?.status === 0 ? t("ui.label.save.offline") : t("ui.label.save.failed", { reason: error ? errorText(error) : "" });
    const gone = error?.code === "project_not_found";
    const action = canRetry(error)
      ? el("button", { type: "button", class: "btn btn-secondary", text: t("ui.retry"), onclick: () => s.retryLast?.() })
      : gone
        ? el("a", { class: "btn btn-secondary", href: "#/projects", text: t("ui.nav.go_projects"), onclick: () => setCurrentProject(null) })
        : null;
    box.replaceChildren(el("span", { class: "save-icon", "aria-hidden": "true" }, icon("warning")), el("span", { text }), ...(action ? [action] : []));
  } else {
    s.retryLast = null;
    if (state !== "saved") {
      box.hidden = false;  // a write of this image: from now on it says how it went
    }
    box.replaceChildren(el("span", { class: "save-icon", "aria-hidden": "true" }, state === "saved" ? icon("check") : null), el("span", { text: t(`ui.label.save.${state}`) }));
  }
}

/**
 * Write the heading of the list: its title, and the number of its images only when a level or a state narrows the
 * open tab (the tab has its own number).
 * @param {Object} s - the state of the editor.
 */
export function paintQueueCount(s) {
  const count = q(s, "#label-queue-count");
  count.textContent = s.reviewFilter.openCount() === null ? t("ui.data.count", { count: s.queue.state().total }) : "";
  count.hidden = !count.textContent;
  q(s, "#label-queue-title").textContent = t(queueTitle(s.filter));
}

/**
 * Show the queue count and enable the buttons that depend on the position.
 * @param {Object} s - the state of the editor.
 */
export function paintQueue(s) {
  paintCheck(s);
  const { total } = s.queue.state();
  const index = s.queue.index();
  q(s, "#label-position").textContent = index < 0 ? t("ui.label.queue.empty") : positionText(s.filter, index, total);
  q(s, "#label-prev").disabled = index <= 0;
  q(s, "#label-next").disabled = index < 0 || index >= total - 1;
  paintGoto((selector) => q(s, selector), index, total);
  paintQueueCount(s);
  s.reviewFilter.setOrderReady(s.queue.state().orderReady);
  if (!s.queue.state().loading) {
    s.filters.announce(total);
  }
}

/**
 * Show the zoom and enable the zoom buttons.
 * @param {Object} s - the state of the editor.
 * @param {number} zoom - 1 is "fit".
 */
export function paintZoom(s, zoom) {
  q(s, "#label-zoom").textContent = formatZoom(zoom);
  q(s, "#label-fit").disabled = zoom === 1;
  q(s, "#label-zoom-out").disabled = zoom === 1;
}

/**
 * Draw the "current label" strip of the image on screen (the class, how it was set and when) and the Info tab.
 * @param {Object} s - the state of the editor.
 */
export function paintCurrent(s) {
  const image = s.queue.current();
  const holder = q(s, "#label-current");
  const item = image?.label ? s.byId.get(image.label.class_id) : null;
  const labeled = Boolean(item) || Boolean(s.multi && image?.label);  // "none of these" is a label with no class
  holder.classList.toggle("is-labeled", labeled);
  holder.style.setProperty("--c", item ? item.color : "transparent");
  q(s, "#label-clear").disabled = !labeled;
  paintNone(s);
  q(s, "#label-undo").disabled = !s.session.canUndo();
  q(s, "#label-redo").disabled = !s.session.canRedo();
  const guess = image && !labeled && s.openSuggestion?.image_id === image.id && !hiddenHeld(s, image) ? s.openSuggestion : null;
  const guessed = guess && guess.level !== DONT_KNOW ? (s.byId.get(guess.class_id) ?? null) : null;
  if (guess) {
    s.outline.show(guess.level);
  } else {
    s.outline.hide();
  }
  if (!image) {
    holder.replaceChildren();
    s.info.update(null);
    return;
  }
  let how = "";
  const cached = labeled ? s.session.cached(image.id) : null;
  const source = labeled ? (image.label.source ?? cached?.source ?? "human") : null;
  if (labeled) {
    const said = source === "human" && cached?.via === "import" ? "imported" : source;  // a mapping a person chose
    how = [t(`ui.label.source.${said}`), cached?.via === "batch" ? t("ui.label.source.batch") : null, cached?.at ? formatDate(cached.at) : null].filter(Boolean).join(" · ");
  }
  s.info.update({
    image,
    name: image.name,
    size: t("ui.data.lightbox.dimensions", { width: formatNumber(image.width), height: formatNumber(image.height) }),
    position: positionText(s.filter, s.queue.index(), s.queue.state().total),
    item: item ?? null,
    source,
    via: cached?.via ?? null,
    how,
    measureOnly: s.project.type === ANOMALY && Boolean(item) && !item.reserved,  // a defect never teaches the model
    hasReference: Boolean(image.reference),
    history: historyLines(s.session.cached(image.id), s.byId),
    rejected: (s.session.cached(image.id)?.rejected ?? [])
      .filter((row) => !row.forgotten_at && s.byId.has(row.class_id))
      .map((row) => ({ item: s.byId.get(row.class_id), model: row.model, at: row.at })),
    suggestion: guess
      ? {
          item: guessed,
          level: guess.level,
          anomaly: s.project.type === ANOMALY,
          second: s.byId.get(guess.top[1]?.class_id) ?? null,
          model: guess.model,
          near: guess.near.filter((example) => s.byId.has(example.class_id)).map((example) => ({ imageId: example.image_id, item: s.byId.get(example.class_id) })),
        }
      : null,
  });
  if (!labeled) {
    // the sentence "no label yet" is dropped next to a suggestion: the chip and the answers already say it, and the
    // room goes to the chip and the note of the rejected classes
    const held = heldPieces(s, image, guess);
    holder.replaceChildren(
      ...held,
      ...(guess
        ? [strip(s, guess, guessed), answerButtons(s, guessed), setDrops(s, guess), rejectedLine(s, guess, guessed)].filter(Boolean)
        : held.length > 0 ? [] : [el("span", { class: "current-state", text: t(s.project.type === ANOMALY ? "ui.label.current.none_anomaly" : "ui.label.current.none") })]),
    );
    return;
  }
  holder.replaceChildren(
    el("span", { class: "current-state", text: t("ui.label.current.is") }),
    ...(s.multi ? setChips(s, image, source) : [personChip(item, { source, via: cached?.via ?? null, extra: "current-chip" })]),
    el("span", { class: "muted current-how", text: how }),
  );
}

/**
 * Build the chips of every class of an image with several classes per image ("None of these" for none).
 * @param {Object} s - the state of the editor.
 * @param {Object} image - the image on screen.
 * @param {string} source - how the classes were set.
 * @returns {HTMLElement[]} the chips.
 */
function setChips(s, image, source) {
  const items = (setOf(image) ?? []).map((id) => s.byId.get(id)).filter(Boolean);
  return items.length === 0 ? [noneChip("current-chip")] : items.map((item) => personChip(item, { source, extra: "current-chip" }));
}

/**
 * Build the chip of the suggestion in the strip; it is described by the note of the classes rejected there.
 * @param {Object} s - the state of the editor.
 * @param {Object} guess - the suggestion on screen.
 * @param {Object|null} guessed - the suggested class, or null.
 * @returns {HTMLElement} the chip.
 */
function strip(s, guess, guessed) {
  const several = s.multi && Array.isArray(guess.classes);
  const shown = several ? setItems(s, guess) : [guessed];
  const chip = suggestionChip(shown[0], guess.level, "", rejectedItems(s, guess), s.project.type === ANOMALY);
  if (several) {
    showSet(chip, shown, guess.level);
  } else if (rejectedItems(s, guess).length > 0) {
    chip.setAttribute("aria-describedby", "label-suggest-note");
  }
  return chip;
}

/**
 * Give the classes of a suggestion with several classes per image, or a "None of these" stand-in when it has none.
 * @param {Object} s - the state of the editor.
 * @param {Object} guess - the suggestion on screen, with `classes` (`[{class_id, score}]`).
 * @returns {Array<Object>} the classes to show, each with `name` and `color`.
 */
function setItems(s, guess) {
  const items = guess.classes.map((row) => s.byId.get(row.class_id)).filter(Boolean);
  return items.length > 0 ? items : [{ name: t("ui.label.none_of_these"), color: NONE_SWATCH }];
}

/**
 * Turn the chip of a suggestion into the chip of a set: one level, the swatch and name of every class.
 * @param {HTMLElement} chip - the chip built for the first class.
 * @param {Array<Object>} shown - the classes of the set.
 * @param {string} level - the level of the suggestion.
 */
function showSet(chip, shown, level) {
  const names = shown.map((item) => item.name).join(", ");
  chip.querySelector(".suggest-name").before(...shown.slice(1).map((item) => classSwatch(item)));
  chip.querySelector(".suggest-name").textContent = names;
  const said = suggestionText({ name: names }, level);
  chip.title = said;
  chip.setAttribute("aria-label", said);
}

/**
 * Build the buttons that take one class out of a suggested set ("Not Tree"), when it suggests two classes or more.
 * @param {Object} s - the state of the editor.
 * @param {Object} guess - the suggestion on screen.
 * @returns {HTMLElement|null} the group, or null for one class per image, a set of one class or "None of these".
 */
function setDrops(s, guess) {
  const items = s.multi && Array.isArray(guess.classes) && guess.level !== DONT_KNOW
    ? guess.classes.map((row) => s.byId.get(row.class_id)).filter(Boolean)
    : [];
  if (items.length < 2) {
    return null;
  }
  return el(
    "span",
    { class: "suggest-drops", role: "group", "aria-label": t("ui.review.not_classes") },
    ...items.map((item) => el(
      "button",
      { type: "button", class: "btn btn-ghost btn-sm suggest-drop", title: t("ui.review.not_class_title", { name: item.name }), onclick: () => rejectClass(s, item.id) },
      el("span", { class: "suggest-drop-icon", "aria-hidden": "true" }, icon("close")),
      el("span", { text: t("ui.review.not_class", { name: item.name }) }),
    )),
  );
}

/**
 * Give the classes the person rejected on the image of a suggestion (those that still exist).
 * @param {Object} s - the state of the editor.
 * @param {Object} guess - the suggestion.
 * @returns {Array<Object>} the classes.
 */
function rejectedItems(s, guess) {
  const label = s.session.cached(s.queue.current()?.id);
  const forgotten = new Set((label?.rejected ?? []).filter((row) => row.forgotten_at).map((row) => row.class_id));
  return (guess.rejected ?? []).filter((id) => !forgotten.has(id)).map((id) => s.byId.get(id)).filter(Boolean);
}

/**
 * Build the line under the chip that says the suggestion is a second guess ("You rejected Snow before.").
 * @param {Object} s - the state of the editor.
 * @param {Object} guess - the suggestion.
 * @param {Object|null} guessed - the suggested class, or null when every class was rejected.
 * @returns {HTMLElement|null} the line, or null when nothing was rejected there.
 */
function rejectedLine(s, guess, guessed) {
  const text = rejectedNote(rejectedItems(s, guess), guessed === null && !guess.class_id);
  return text ? el("p", { class: "suggest-note", id: "label-suggest-note", title: text }, el("span", { "aria-hidden": "true" }, icon("x_circle")), el("span", { text })) : null;
}

/**
 * Show the legend only when there is something to explain: a label of a person or a suggestion.
 * @param {Object} s - the state of the editor.
 */
export function paintLegend(s) {
  s.legend.element.hidden = !s.review || (s.review.to_review ?? 0) + (s.review.labeled ?? 0) === 0;
}

/**
 * Build what the strip says of an image kept to measure, however it came on screen (the review with the images
 * kept to measure, every image of the project, or Open in Label of Data): a chip whose tooltip says why, then,
 * without a suggestion on screen, the line "Choosing a class takes it out of the measure" and "Show suggestion"
 * while a version can suggest and the person did not ask yet. It sits in the strip, so the image does not move.
 * @param {Object} s - the state of the editor.
 * @param {Object} image - the image on screen without a label.
 * @param {Object|null} guess - the suggestion on screen, or null.
 * @returns {HTMLElement[]} the pieces; none when the image is not kept to measure.
 */
function heldPieces(s, image, guess) {
  if (!isHeld(s, image)) {
    return [];
  }
  const chip = el("span", { class: "chip chip-warn held-chip", title: t("ui.label.current.held") }, el("span", { class: "held-icon", "aria-hidden": "true" }, icon("warning")), el("span", { text: t("ui.label.held_chip") }));
  if (guess) {
    return [chip];
  }
  const note = el("span", { class: "muted held-text", text: t("ui.label.held_note"), title: t("ui.label.held_note") });
  if (!s.hasModel || s.revealed.has(image.id)) {
    return [chip, note];
  }
  return [chip, note, el("button", { type: "button", class: "btn btn-secondary btn-sm held-show", text: t("ui.review.show_suggestion"), onclick: () => revealHeld(s, image) })];
}

/**
 * Show the suggestion of an image kept to measure (the person asked: the image stops being blind).
 * @param {Object} s - the state of the screen.
 * @param {Object} image - the image whose suggestion is shown.
 */
function revealHeld(s, image) {
  s.revealed.add(image.id); loadSuggestion(s, image); paintCurrent(s);
}

/**
 * Build the buttons that answer the suggestion on screen: Accept, another class and Reject; a Don't know offers
 * only "Pick a class" (it has no guess to accept or reject). In an anomaly type with two classes there is only one
 * other class, so Reject offers it first ("It is Defect", key X) and "Send to To label" second.
 * @param {Object} s - the state of the editor.
 * @param {Object|null} guessed - the suggested class, or null for Don't know.
 * @returns {HTMLElement} the group of buttons.
 */
function answerButtons(s, guessed) {
  const other = guessed ? otherSide(s) : null;
  const pick = el(
    "button",
    { type: "button", class: "btn btn-secondary answer-pick", title: guessed ? null : t("ui.review.dont_know_keys"), onclick: () => openSearch(s) },
    el("span", { class: "answer-long", text: t(guessed ? "ui.review.pick" : "ui.review.pick_class") }),
    el("span", { class: "answer-short", text: t(guessed ? "ui.review.pick_short" : "ui.review.pick_class_short") }),
  );
  const rejecting = other
    ? [
      el("button", { type: "button", class: "btn btn-secondary answer-other", text: t("ui.review.it_is", { name: other.name }), title: t("ui.review.it_is_key", { name: other.name }), onclick: () => reject(s) }),
      el("button", { type: "button", class: "btn btn-ghost answer-send", text: t("ui.review.send_to_label"), title: t("ui.review.send_to_label_title"), onclick: () => sendToLabel(s) }),
    ]
    : [guessed ? el("button", { type: "button", class: "btn btn-secondary", text: t("ui.review.reject"), title: t("ui.review.reject_key"), onclick: () => reject(s) }) : null];
  return el(
    "span",
    { class: "answer-buttons", role: "group", "aria-label": t("ui.review.answers") },
    guessed ? el("button", { type: "button", class: "btn btn-primary", text: t("ui.review.accept"), title: t("ui.review.accept_key"), onclick: () => accept(s) }) : null,
    other ? null : pick,
    ...rejecting,
  );
}

/**
 * Show a sentence and a link instead of the screen (no classes yet, no images yet).
 * @param {Object} s - the state of the editor.
 * @param {string} textKey - the text.
 * @param {string} linkKey - the text of the link.
 * @param {string} href - where the link goes.
 */
export function showEmpty(s, textKey, linkKey, href) {
  showLabelEmpty(s.root, s.signal, textKey, linkKey, href);
}

/**
 * Show the empty state of the list where the image was (one sentence and the one button that helps), or hide it.
 * @param {Object} s - the state of the editor.
 * @param {string|null} text - the sentence, or null to hide the empty state.
 * @param {{label: string, onClick: Function}|null} [action] - the button, or null for none.
 */
export function showEmptyState(s, text, action) {
  q(s, "#label-empty-state").hidden = text === null;
  if (text !== null) {
    q(s, "#label-empty-state-text").textContent = text;
    const button = q(s, "#label-empty-state-action");
    button.hidden = !action;
    button.textContent = action?.label ?? "";
    button.onclick = action?.onClick ?? null;
  }
}

/**
 * Show a note under the label strip (end of the queue, everything labelled), with an optional button.
 * @param {Object} s - the state of the editor.
 * @param {string|null} text - the text, or null to hide the note.
 * @param {{label: string, onClick: Function}} [action] - a button.
 */
export function showNote(s, text, action) {
  s.endNote = false;
  const note = q(s, "#label-note");
  note.hidden = text === null;
  note.replaceChildren(...(text === null ? [] : [el("span", { text }), action ? el("button", { type: "button", class: "btn btn-secondary", text: action.label, onclick: action.onClick }) : null].filter(Boolean)));
}

/**
 * Show the suggestions of a newer version (Show, Shift+N): the list and the counts are read again for the same
 * filter, the open image is selected again (else the nearest next by its old place) at the same scroll offset, and
 * its suggestion is drawn again. A label already stored is never touched.
 * @param {Object} s - the state of the editor.
 * @param {number} model - the version to show.
 * @returns {Promise<void>} resolves when the list is in; rejects when it could not be read (the line stays).
 */
export async function showNewer(s, model) {
  const image = s.queue.current();
  const keep = image ? { id: image.id, index: s.queue.index() } : { id: "", index: 0 };
  s.suggestions.clear();
  const loaded = await s.queue.reload(s.filter, keep);
  if (!loaded) {
    throw new Error("not loaded");
  }
  if (!s.queue.focus()) {
    q(s, "#label-canvas .canvas")?.focus({ preventScroll: true });  // the focus stays on the open image
  }
  s.loadedModel = model;
  s.review = (await readReview(s)) ?? s.review;
  s.reviewFilter.setCounts(s.review, s.loadedModel);
  paintLegend(s);
  checkVersion(s);
  showWaitingSuggestions(s);
}

/**
 * Say that the list ended, from the counts now: how many images are still not labeled, that the job is done, or
 * that everything is. The note follows the counts while it is on screen (`endNote`).
 * @param {Object} s - the state of the editor.
 */
export function showEnd(s) {
  if (s.summary.unlabeled > 0) {
    const { text, action } = endOfUnlabeled(s);
    showNote(s, text, action);
  } else if (s.scope?.job != null) {
    const next = s.scopeInfo.jobs[s.scopeInfo.jobs.indexOf(s.scope.job) + 1];
    showNote(s, 
      t("ui.label.end.job_done", { job: s.scope.job }),
      next === undefined ? { label: t("ui.label.go_data"), onClick: () => showEndOnClick2(s) } : { label: t("ui.label.end.next_job", { job: next }), onClick: () => goToJob(s, next) },
    );
  } else {
    showNote(s, t("ui.label.end.done"), { label: t("ui.label.go_data"), onClick: () => showEndOnClick3(s) });
  }
  s.endNote = true;
}

/**
 * Give the end-of-list note while images are still not labeled: the images to label, else the suggestions that
 * wait for an answer (a learning made them), each with the button that opens the segment holding them.
 * @param {Object} s - the state of the editor (`summary`, `review` and `filter`).
 * @returns {{text: string, action: {label: string, onClick: Function}}} the sentence and its button.
 */
function endOfUnlabeled(s) {
  const toLabel = s.review ? (s.review.to_label ?? 0) : s.summary.unlabeled;
  const toReview = s.review?.to_review ?? 0;
  if (toLabel === 0 && toReview > 0) {
    const open = () => chooseReview(s, { segment: "review", level: null });
    return { text: t("ui.label.end.review", { count: toReview }), action: { label: t("ui.label.end.show_review"), onClick: open } };
  }
  const count = toLabel > 0 ? toLabel : s.summary.unlabeled;
  const here = s.filter.kind === "to_label" || s.filter.kind === "unlabeled";
  const action = here
    ? { label: t("ui.label.end.reload"), onClick: () => s.queue.reload(s.filter) }
    : { label: t("ui.label.end.show_unlabeled"), onClick: () => chooseReview(s, { segment: "to_label", level: null }) };
  return { text: t("ui.label.end.more", { count }), action };
}

/**
 * The `onClick` callback of `showEnd`.
 * @param {Object} s - the state of the screen.
 */
function showEndOnClick2(s) {
  window.location.hash = sectionHref("data");
}

/**
 * The `onClick` callback of `showEnd`.
 * @param {Object} s - the state of the screen.
 */
function showEndOnClick3(s) {
  window.location.hash = sectionHref("data");
}

/**
 * Take the classes out of the filter ("Show all classes" of an empty list); the segment stays.
 * @param {Object} s - the state of the editor.
 */
function showAllClasses(s) {
  s.classIds = [];
  s.filter = withClassIds(s.filter, []);
  keepClassesInRoute(s.filter, s.classes);
  s.filters.set(s.filter);
  s.queue.reload(s.filter);
  refreshSummary(s);
}

/**
 * Say why the list is empty, with the one button that helps (the sentence and the button come from `emptyList`).
 * @param {Object} s - the state of the editor.
 */
export function showListEmpty(s) {
  if (isChecking(s)) {
    showCheckEnd(s);
    return;
  }
  const classNames = s.classIds.map((id) => s.byId.get(id)?.name).filter(Boolean);
  const empty = emptyList({ kind: s.filter.kind, hasModel: s.hasModel, level: s.filter.level ?? null, includeHeld: s.includeHeld, review: s.review, waiting: s.summary?.unlabeled ?? 0, classNames });
  showEmptyState(s, empty.text, { label: empty.label, onClick: () => (empty.next === null ? s.learn.button.querySelector("button")?.focus() : empty.next.classes ? showAllClasses(s) : chooseReview(s, empty.next)) });
}

/**
 * Show the scope in the header: the Task and Job selects and, on a job, the buttons for the previous and the next one.
 * @param {Object} s - the state of the editor.
 */
export function paintScope(s) {
  const holder = q(s, "#label-scope");
  holder.hidden = false;
  s.scopeBar.refresh();
  const strip = s.scope?.job != null && s.scopeInfo !== null ? createScopeStrip({ task: s.scopeInfo.task, job: s.scope.job, jobs: s.scopeInfo.jobs, state: s.scopeInfo.states[s.scope.job] ?? "new", canFinish: canFinishJob(s), onJob: (...args) => goToJob(s, ...args), onFinish: () => finishJob(s, paintScope) }) : null;
  holder.replaceChildren(s.scopeBar.element, ...(strip ? [strip] : []));
}

/**
 * Tell whether an image is kept to measure (a reference nobody has seen): its suggestion is held back.
 * @param {Object} s - the state of the editor.
 * @param {Object|null} image - the image of the queue.
 * @returns {boolean} true when it measures.
 */
export function isHeld(s, image) {
  return Boolean(image?.reference && !image.reference.seen);
}

/**
 * Tell whether the suggestion of an image kept to measure is still hidden (the person did not ask to see it).
 * @param {Object} s - the state of the editor.
 * @param {Object} image - the image of the queue.
 * @returns {boolean} true while it stays blind.
 */
export function hiddenHeld(s, image) {
  return isHeld(s, image) && !s.revealed.has(image.id);
}
