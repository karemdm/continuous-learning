/**
 * "Accept the likely" of the Label screen of boxes: the dialog that accepts every Likely
 * suggested box of the scope as it is, after a person checked a sample.
 *
 * The dialog counts the boxes and images, opens a seeded sample (a third of the batch, from 10 up to 30 boxes drawn
 * at random from the batch, cropped from the image) that the person marks right or wrong, with the mouse or the keys
 * (1 right, 2 wrong, arrows to move), and says how many of the ones accepted without a check may still be wrong
 * ("30 of 30 right: up to about 1 in 10 of the 970 not checked may still be wrong", the bound comes from the core and
 * counts the size of the batch; when the sample holds the whole batch it says that none is accepted unchecked). Then "Accept as they are" queues a light job (progress,
 * Cancel), leaving out the images of what was marked wrong (they stay to review one by one); the boxes become
 * `accepted_batch`, which is not an example, unless the person ticks "Also use as examples" (those marked right in
 * the sample are written `confirmed` and teach). Images the job could not write are listed with the reason, with an
 * Undo that takes the batch back. Nothing is ever called safe. The accept sends the runs the sample was drawn from:
 * when a newer version replaced the suggestions meanwhile, the server refuses it and the dialog asks for a new sample.
 *
 * The same dialog serves the segmentation type (`shaped`): the sample is of masks and regions, each crop shows the
 * pixels of the suggestion tinted over the image, the words say masks, and there is no "Also use as examples"
 * (the batch of masks and regions never teaches). It also serves the types of a class of the whole image
 * (`whole`): the sample shows the images with their suggested class, and there is no "Also use as examples" either.
 *
 * With `above` ("Accept all above 0,25…" of boxes, masks and regions) the dialog accepts every suggestion of the
 * scope with a score of at least the one of the slider, Uncertain ones too: it says how many and that they stay as
 * reviewed and never become examples, with no sample and no "Also use as examples", then runs the same job.
 * @module components/boxes/box-batch
 */

import { api, codeText, errorText } from "../../shell/api.js";
import { openDialog } from "../../shell/dialog.js";
import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { hotkeyLabel, isHotkey, isPlainPress } from "../../shell/hotkeys.js";
import { t } from "../../shell/i18n.js";
import { FINISHED_STATES, cancelJob, pollJob } from "../../shell/poll.js";
import { cutoffText } from "../review/score-cutoff.js";
import { scopeQuery } from "../scope-bar.js";

const SAMPLE = 30;  // the most a sample shows
const SAMPLE_MIN = 10;  // the fewest, when the batch has that many
const PAD = 0.16;  // how much of the box size shows around it on each side in a crop
const CROP = 144;  // the width of a crop, in CSS pixels
const TINT = [255, 64, 160];  // the colour the pixels of a sampled mask are tinted with
const TINT_ALPHA = 150;

/**
 * Tint the pixels of a sampled mask over a crop that is already drawn.
 * @param {HTMLCanvasElement} canvas - the crop.
 * @param {HTMLImageElement} pixels - the PNG of the mask (the size of the image; a pixel is set when it is not black).
 * @param {number[]} region - the part of the image the crop shows, relative to the image: `[left, top, width, height]`.
 */
function tintMask(canvas, pixels, region) {
  const [left, top, width, height] = region;
  const layer = el("canvas", { width: String(canvas.width), height: String(canvas.height) });
  const paint = layer.getContext("2d", { willReadFrequently: true });
  const wide = pixels.naturalWidth;
  const high = pixels.naturalHeight;
  paint.drawImage(pixels, left * wide, top * high, width * wide, height * high, 0, 0, layer.width, layer.height);
  const picture = paint.getImageData(0, 0, layer.width, layer.height);
  for (let at = 0; at < picture.data.length; at += 4) {
    const set = picture.data[at] > 127;
    picture.data[at] = TINT[0];
    picture.data[at + 1] = TINT[1];
    picture.data[at + 2] = TINT[2];
    picture.data[at + 3] = set ? TINT_ALPHA : 0;
  }
  paint.putImageData(picture, 0, 0);
  canvas.getContext("2d").drawImage(layer, 0, 0);
}

/**
 * Draw the crop of a box on its canvas once the thumbnail has loaded: a square around the box, then the frame of the
 * box or, for a mask or region, the tint of its pixels.
 * @param {HTMLCanvasElement} canvas - the canvas of the crop.
 * @param {HTMLImageElement} picture - the loaded thumbnail.
 * @param {{bbox: number[]}} item - the suggestion.
 * @param {?string} maskUrl - the PNG of the suggestion, or null for a box.
 */
function drawCrop(canvas, picture, item, maskUrl) {
  const [x, y, w, h] = item.bbox;
  const width = picture.naturalWidth;
  const height = picture.naturalHeight;
  // a square around the box with a margin, moved inside the image: the crop always fills the tile (no bars)
  const side = Math.min(Math.min(width, height), Math.max(w * width, h * height) * (1 + 2 * PAD));
  const left = Math.min(Math.max(0, (x + w / 2) * width - side / 2), width - side);
  const top = Math.min(Math.max(0, (y + h / 2) * height - side / 2), height - side);
  const scale = canvas.width / side;
  const draw = canvas.getContext("2d");
  draw.drawImage(picture, left, top, side, side, 0, 0, canvas.width, canvas.height);
  if (maskUrl) {
    const pixels = new Image();
    pixels.addEventListener("load", () => tintMask(canvas, pixels, [left / width, top / height, side / width, side / height]));
    pixels.src = maskUrl;
    return;
  }
  const frame = [(x * width - left) * scale, (y * height - top) * scale, w * width * scale, h * height * scale];
  draw.lineWidth = 6;  // a white line of 2 px between two black ones of 1 px (the canvas is drawn at twice its size)
  draw.strokeStyle = "#000";
  draw.strokeRect(...frame);
  draw.lineWidth = 4;
  draw.strokeStyle = "#fff";
  draw.strokeRect(...frame);
}

/**
 * Draw the crop of a sampled box, mask or region: the image around it, with the box outlined or the pixels tinted.
 * @param {{image_id: string, bbox: number[]}} item - the sampled suggestion (relative `[x, y, w, h]`).
 * @param {?string} maskUrl - the PNG of the suggestion (masks and regions), or null for a box.
 * @returns {HTMLCanvasElement} the canvas (it fills in when the thumbnail has loaded).
 */
function cropOf(item, maskUrl) {
  const canvas = el("canvas", { class: "batch-crop", width: String(CROP * 2), height: String(CROP * 2), "aria-hidden": "true" });
  const picture = new Image();
  picture.addEventListener("load", () => drawCrop(canvas, picture, item, maskUrl));
  picture.src = `/api/images/${item.image_id}/thumb`;
  return canvas;
}

/**
 * Show the thumbnail of a sampled image whose suggestion is the class of the whole image.
 * @param {{image_id: string}} item - the sampled suggestion.
 * @returns {HTMLImageElement} the thumbnail.
 */
function wholeOf(item) {
  return el("img", { class: "batch-crop batch-whole", src: `/api/images/${item.image_id}/thumb`, alt: "", loading: "lazy" });
}

/**
 * Choose how many suggestions the sample shows: a third of the batch, from 10 up to 30 (never more than there are).
 * @param {number} count - the Likely suggestions of the batch.
 * @returns {number} the size of the sample.
 */
export function sampleSize(count) {
  return Math.min(count, Math.max(SAMPLE_MIN, Math.min(SAMPLE, Math.ceil(count / 3))));
}

/**
 * Group the reasons of the skipped images into one line each.
 * @param {Array<{image_id: string, code: string}>} skipped - the images the job could not write.
 * @returns {string[]} lines such as "3 x This image changed".
 */
function reasonLines(skipped) {
  const counts = new Map();
  for (const item of skipped) {
    counts.set(item.code, (counts.get(item.code) ?? 0) + 1);
  }
  return [...counts].map(([code, count]) => `${formatNumber(count)} × ${codeText(code)}`);
}

/**
 * Build the state of the dialog: the options, the marks of the sample and the elements.
 * @param {Object} options - how it works (see `openBoxBatch`).
 * @returns {Object} the state.
 */
function createState(options) {
  const { scope, likely, shaped, whole, above } = options;
  const own = whole ? "ui.boxbatch.class." : shaped ? "ui.maskbatch." : "ui.boxbatch.";  // the words that name the thing; the rest is shared
  const s = { ...options, own, query: new URLSearchParams(scope ? scopeQuery(scope) : {}), marks: new Map(), cards: [], drawn: [], runs: null, running: false, boundTimer: null, sampled: 0, result: null, undone: false, closing: new AbortController(), dialog: null };
  s.sampleHost = el("div", { class: "batch-sample", hidden: true });
  s.verdict = el("p", { class: "batch-verdict", role: "status", "aria-live": "polite" });
  s.example = el("input", { type: "checkbox", id: "batch-example" });
  const exampleRow = el("div", { class: "batch-example" }, el("span", { class: "batch-example-line" }, s.example, el("label", { for: "batch-example", text: t("ui.boxbatch.example") })), el("p", { class: "muted", text: t("ui.boxbatch.example_hint") }));
  s.openSample = el("button", { type: "button", class: "btn btn-primary", text: t(`${own}sample`, { count: sampleSize(likely.boxes) }), onclick: () => drawSample(s) });
  s.progress = el("div", { class: "batch-progress", hidden: true });
  s.form = above ? aboveForm(s) : el(
    "div",
    { class: "form batch-form" },
    el("p", { text: t(`${own}intro`, { boxes: formatNumber(likely.boxes), images: formatNumber(likely.images) }) }),
    el("p", { class: "muted", text: t(`${own}note`) }),
    s.openSample,
    s.sampleHost,
    ...(shaped || whole ? [] : [exampleRow]),
    s.verdict,
  );
  s.body = el("div", { class: "batch-dialog" }, s.form, s.progress);
  return s;
}

/**
 * Build the form of "Accept all above 0,25…": how many suggestions have that score or more, and what accepting
 * them means (Uncertain ones too, never examples).
 * @param {Object} s - the state of the dialog (`above`: the score and the suggestions and images from it).
 * @returns {HTMLElement} the form.
 */
function aboveForm(s) {
  const { score, boxes, images } = s.above;
  const words = { score: cutoffText(score), boxes: formatNumber(boxes), images: formatNumber(images) };
  return el("div", { class: "form batch-form" }, el("p", { text: t(`${s.own}above.intro`, words) }), el("p", { class: "muted", text: t("ui.likelybatch.above_note") }), s.verdict);
}

/** How far "1 in k" may overstate the share of the count of the server and still be said (10%). */
const SHARE_SLACK = 1.1;

/**
 * Choose the sentence of the bound: none left unchecked, "1 in k" of the unchecked ones, or the count of the
 * server (`most` of the `unchecked`). "1 in k" comes from a bound of the share rounded down to a whole k, so it is
 * said only when it stays close to `most / unchecked` and never below it; else, and when it would read oddly (a
 * few left, or most of them at risk), the count is said.
 * @param {{k: ?number, unchecked: number, most: number}} out - the answer of the bound.
 * @param {boolean} right - true when every suggestion marked was right.
 * @returns {string} the key of the sentence.
 */
export function boundKey(out, right) {
  if ((out.unchecked ?? 0) === 0) {
    return right ? "ui.boxbatch.bound.right_all" : "ui.boxbatch.bound.wrong_all";
  }
  const share = out.most / out.unchecked;
  if (out.k >= 2 && out.most >= 2 && 1 / out.k >= share && 1 / out.k <= share * SHARE_SLACK) {
    return right ? "ui.boxbatch.bound.right" : "ui.boxbatch.bound.wrong";
  }
  return right ? "ui.boxbatch.bound.right_most" : "ui.boxbatch.bound.wrong_most";
}

/**
 * Say how many of the suggestions accepted without a check may still be wrong, from the ones marked so far.
 * @param {Object} s - the state of the dialog.
 * @returns {Promise<void>} resolves when the sentence is on screen.
 */
async function paintVerdict(s) {
  const checked = s.marks.size;
  const wrong = [...s.marks.values()].filter((right) => !right).length;
  if (checked === 0) {
    s.verdict.textContent = s.sampled > 0 ? t(`${s.own}bound.none`) : "";
    return;
  }
  try {
    const out = await api(`${s.base}/suggestions/bound?checked=${checked}&wrong=${wrong}&total=${Math.max(s.likely.boxes, checked)}`, { quiet: true });
    if (s.marks.size !== checked) {
      return;  // another mark came in: its answer paints
    }
    const words = { w: wrong, n: checked, k: out.k, most: out.most, rest: out.unchecked };
    const line = t(boundKey(out, wrong === 0), words);
    s.verdict.textContent = wrong === 0 ? line : `${line} ${t("ui.boxbatch.left_out", { count: leftOut(s).length })}`;
  } catch (error) {
    s.verdict.textContent = errorText(error);
  }
}

/**
 * Give the images of the sample marked wrong: the batch leaves them out, to be reviewed one by one.
 * @param {Object} s - the state of the dialog (`marks` by position in the sample, `drawn` the sampled items).
 * @returns {string[]} the image ids, each once.
 */
function leftOut(s) {
  const ids = [...s.marks].filter(([, right]) => !right).map(([place]) => s.drawn[place].image_id);
  return [...new Set(ids)];
}

/**
 * Give the suggestions of the sample marked right on an image not left out: written as checked by a person, they teach.
 * @param {Object} s - the state of the dialog (`marks` by position in the sample, `drawn` the sampled items).
 * @param {string[]} skip - the images left out.
 * @returns {{image_id: string, id: string, run: ?string}[]} the image, the id and the run of each suggestion.
 */
function checkedOf(s, skip) {
  const right = [...s.marks].filter(([place, ok]) => ok && !skip.includes(s.drawn[place].image_id));
  return right.map(([place]) => {
    const item = s.drawn[place];
    return item.run ? { image_id: item.image_id, id: item.id, run: item.run } : { image_id: item.image_id, id: item.id };
  });
}

/**
 * Give the weight to the two buttons: opening the sample is the main step until a box is marked, then accepting is.
 * @param {Object} s - the state of the dialog.
 */
function paintWeight(s) {
  const marked = s.marks.size > 0 || Boolean(s.above);
  s.openSample.classList.toggle("btn-primary", !marked);
  s.openSample.classList.toggle("btn-secondary", marked);
  const accepting = s.dialog.element.querySelector(".dialog-foot .btn:last-child");
  accepting?.classList.toggle("btn-primary", marked);
  accepting?.classList.toggle("btn-secondary", !marked);
}

/**
 * Mark a sampled box right or wrong and say what that means for the batch.
 * @param {Object} s - the state of the dialog.
 * @param {number} place - the position in the sample.
 * @param {boolean} right - true for right.
 * @param {HTMLElement} card - the card of the box.
 */
function mark(s, place, right, card) {
  s.marks.set(place, right);
  for (const button of card.querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String((button.dataset.right === "true") === right));
  }
  card.dataset.mark = right ? "right" : "wrong";
  s.rest.disabled = s.marks.size === s.cards.length;  // nothing left to mark right at once
  paintWeight(s);
  window.clearTimeout(s.boundTimer);
  s.boundTimer = window.setTimeout(() => paintVerdict(s), 120);
}

/**
 * Mark every sampled box not marked yet as right.
 * @param {Object} s - the state of the dialog.
 */
function markRest(s) {
  s.cards.forEach((card, place) => {
    if (!s.marks.has(place)) {
      mark(s, place, true, card);
    }
  });
}

/**
 * The keys of the sample: 1 marks the focused card right, 2 wrong (then the next card takes the focus); the arrows
 * move between the cards. 1 and 2 are declared in `shell/key-catalog.js` (Settings can change them); the sample sits
 * in a dialog, where the shortcuts of the app stay off, so it answers them here.
 * @param {Object} s - the state of the dialog.
 * @param {KeyboardEvent} event - the key.
 */
function onSampleKey(s, event) {
  const place = s.cards.indexOf(event.target.closest?.(".batch-card"));
  if (place < 0 || !isPlainPress(event)) {
    return;
  }
  const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key];
  const right = isHotkey("batch.right", event);
  if (right || isHotkey("batch.wrong", event)) {
    mark(s, place, right, s.cards[place]);
    s.cards[Math.min(place + 1, s.cards.length - 1)].focus();
  } else if (step !== undefined) {
    s.cards[Math.min(Math.max(place + step, 0), s.cards.length - 1)].focus();
  } else {
    return;
  }
  event.preventDefault();
  event.stopPropagation();
}

/**
 * Draw one card of the sample: the crop, the class and the two buttons.
 * @param {Object} s - the state of the dialog.
 * @param {Object} item - the sampled box.
 * @param {number} place - its position in the sample.
 * @returns {HTMLElement} the card.
 */
function cardOf(s, item, place) {
  const card = el("li", { class: "batch-card", tabindex: "0" });
  const right = el("button", { type: "button", class: "btn btn-secondary btn-sm", "aria-pressed": "false", text: t("ui.boxbatch.right"), onclick: () => mark(s, place, true, card) });
  const wrong = el("button", { type: "button", class: "btn btn-secondary btn-sm", "aria-pressed": "false", text: t("ui.boxbatch.wrong"), onclick: () => mark(s, place, false, card) });
  right.dataset.right = "true";
  wrong.dataset.right = "false";
  const picture = s.whole ? wholeOf(item) : cropOf(item, s.shaped ? `${s.base}/suggestions/${item.image_id}/masks/${item.id}.png` : null);
  card.append(picture, el("span", { class: "batch-class", text: s.className(item.class_id) }), el("span", { class: "batch-buttons" }, right, wrong));
  return card;
}

/**
 * Open the sample: the seeded random draw of up to 30 Likely boxes.
 * @param {Object} s - the state of the dialog.
 * @returns {Promise<void>} resolves when the cards are shown.
 */
async function drawSample(s) {
  s.openSample.disabled = true;
  try {
    const params = new URLSearchParams(s.query);
    params.set("level", "likely");
    params.set("n", String(sampleSize(s.likely.boxes)));
    params.set("seed", String(Math.floor(Math.random() * 1_000_000)));
    const out = await api(`${s.base}/suggestions/sample?${params}`, { quiet: true });
    s.marks.clear();
    paintWeight(s);
    const drawn = s.shaped ? out.masks : out.boxes;
    s.drawn = drawn;
    s.runs = out.runs ?? null;
    s.sampled = drawn.length;
    s.sampleHost.hidden = false;
    s.cards = drawn.map((item, place) => cardOf(s, item, place));
    const grid = el("ul", { class: "batch-grid" }, ...s.cards);
    grid.addEventListener("keydown", (event) => onSampleKey(s, event));
    s.rest = el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.boxbatch.rest_right"), onclick: () => markRest(s) });
    s.sampleHost.replaceChildren(
      el("p", { class: "muted", text: drawn.length === 0 ? t(`${s.own}sample_empty`) : `${t(`${s.own}sample_note`, { count: drawn.length })} ${t("ui.boxbatch.keys", { right: hotkeyLabel("batch.right"), wrong: hotkeyLabel("batch.wrong") })}` }),
      grid,
      ...(drawn.length === 0 ? [] : [s.rest]),
    );
    s.cards[0]?.focus();
    await paintVerdict(s);
  } catch (error) {
    s.sampleHost.hidden = false;
    s.sampleHost.replaceChildren(el("p", { class: "notice notice-error", role: "alert", text: errorText(error) }));
  } finally {
    s.openSample.disabled = false;
  }
}

/**
 * Show the end of the job: how many boxes were accepted and which images were left out and why.
 * @param {Object} s - the state of the dialog.
 * @param {Object} job - the finished job.
 */
function showEnd(s, job) {
  if (job.state === "failed") {
    s.progress.replaceChildren(el("p", { class: "notice notice-error", role: "alert", text: job.error_code ? codeText(job.error_code, job.error_params) : t(`${s.own}failed`) }));
    return;
  }
  const result = job.result ?? {};
  const written = result.written ?? [];
  s.result = written.length > 0 ? result : null;
  if (written.length > 0 && !result.cancelled && (result.skipped ?? []).length === 0 && s.closeWhenDone) {
    s.dialog.close();  // the screen says it with a message that has Undo
    return;
  }
  const text = batchDoneText(s.own, result);
  const skipped = result.skipped ?? [];
  s.progress.replaceChildren(el("p", { role: "status", text }));
  if (skipped.length > 0) {
    s.progress.append(el("p", { class: "muted", text: t("ui.boxbatch.skipped", { count: skipped.length }) }), el("ul", { class: "refused-list" }, ...reasonLines(skipped).map((line) => el("li", { text: line }))));
  }
  if (written.length > 0) {
    s.progress.append(el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.label.undo"), onclick: (event) => undoFromEnd(s, event.currentTarget) }));
  }
}

/**
 * Say what a finished batch did: how many boxes (or images) were accepted, or how many before a stop.
 * @param {string} own - the prefix of the words of the kind (`ui.boxbatch.`, `ui.maskbatch.`, `ui.boxbatch.class.`).
 * @param {Object} result - the result of the job.
 * @returns {string} the sentence.
 */
export function batchDoneText(own, result) {
  return t(result.cancelled ? `${own}stopped` : `${own}done`, { boxes: formatNumber(result.accepted ?? 0), images: formatNumber(result.images ?? 0) });
}

/**
 * Take back what a batch accept wrote: each image is pending review again, unless it changed since.
 * @param {string} base - the type path of the project.
 * @param {Array<{image_id: string, rev: number}>} written - the images the batch wrote (`written` of the job result).
 * @returns {Promise<{undone: number, skipped: Array<{image_id: string, code: string}>}>} what was taken back.
 */
export function undoBatch(base, written) {
  return api(`${base}/suggestions/undo-likely`, { method: "POST", body: { images: written }, quiet: true });
}

/**
 * Say how an undo of a batch went: how many images are pending review again and how many changed since.
 * @param {{undone: number, skipped: Array}} out - the answer of `undoBatch`.
 * @returns {string} the sentence.
 */
export function undoneText(out) {
  const back = t("ui.boxbatch.undone", { count: formatNumber(out.undone) });
  return out.skipped.length === 0 ? back : `${back} ${t("ui.boxbatch.undo_kept", { count: formatNumber(out.skipped.length) })}`;
}

/**
 * The Undo of the end of the dialog: take the batch back and say how it went.
 * @param {Object} s - the state of the dialog.
 * @param {HTMLButtonElement} button - the Undo button.
 * @returns {Promise<void>} resolves when the answer is on screen.
 */
async function undoFromEnd(s, button) {
  button.disabled = true;
  try {
    const out = await undoBatch(s.base, s.result.written);
    s.progress.replaceChildren(el("p", { role: "status", text: undoneText(out) }));
    s.undone = true;
  } catch (error) {
    button.disabled = false;
    s.progress.append(el("p", { class: "notice notice-error", role: "alert", text: errorText(error) }));
  }
}

/**
 * Say what the running job accepts: the Likely suggestions, or, for "Accept all above", those from the score on
 * (Uncertain ones too).
 * @param {Object} s - the state of the dialog.
 * @param {string} which - `running` or `running_of`.
 * @param {Object} [words] - the counts of `running_of`.
 * @returns {string} the sentence.
 */
function runningText(s, which, words = {}) {
  if (!s.above) {
    return t(which === "running" ? `${s.own}running` : `${s.own}running_of`, words);
  }
  const key = which === "running" ? `${s.own}above.running` : `${s.own}above.running_of`;
  return t(key, { ...words, score: cutoffText(s.above.score) });
}

/**
 * Say how far the job is; once a cancel was asked, Cancel says Cancelling and stays disabled.
 * @param {Object} s - the state of the dialog.
 * @param {{line: HTMLElement, cancel: HTMLButtonElement}} shown - the line of the progress and the Cancel button.
 * @param {Object} now - the job as the API gives it.
 */
function paintRunning(s, shown, now) {
  const total = now.progress?.total ?? 0;
  const cancelling = now.cancel_requested === true;
  shown.line.textContent = total > 0 ? runningText(s, "running_of", { done: formatNumber(now.progress.done), total: formatNumber(total) }) : runningText(s, "running");
  shown.cancel.disabled = cancelling;
  shown.cancel.textContent = t(cancelling ? "ui.evaluate.box.measure_cancelling" : "ui.evaluate.box.measure_cancel");
}

/**
 * Ask the server to stop the job and draw the job it gives back.
 * @param {Object} s - the state of the dialog.
 * @param {{line: HTMLElement, cancel: HTMLButtonElement}} shown - the line of the progress and the Cancel button.
 * @param {string} id - the job.
 * @returns {Promise<void>} resolves when the server answered.
 */
async function stopJob(s, shown, id) {
  try {
    const job = await cancelJob(id);
    if (job && !FINISHED_STATES.includes(job.state)) {
      paintRunning(s, shown, job);
    }
  } catch (error) {
    /* the poll shows how the job ended */
  }
}

/**
 * Give the body of the request of the job: the example choice, the task and job worked on, the images left out and
 * the suggestions checked right.
 * @param {Object} s - the state of the dialog.
 * @returns {Object} the body.
 */
function requestOf(s) {
  const request = s.above ? { min_score: s.above.score } : s.shaped || s.whole ? {} : { use_as_example: s.example.checked };
  if (s.scope?.task) {
    request.task = s.scope.task;
    if (s.scope.job) {
      request.job = s.scope.job;
    }
  }
  const skip = leftOut(s);
  if (skip.length > 0) {
    request.leave_out = skip;
  }
  const checked = checkedOf(s, skip);
  if (checked.length > 0) {
    request.checked = checked;
  }
  if (s.runs !== null) {
    request.runs = s.runs;
  }
  return request;
}

/**
 * Go back to the sample step after the server refused the accept because the suggestions changed since the draw:
 * the old sample and its marks are dropped and the verdict says why a new sample is needed.
 * @param {Object} s - the state of the dialog.
 * @param {Error} error - the refusal (`sample_changed`).
 */
function sampleAgain(s, error) {
  s.marks.clear();
  s.drawn = [];
  s.cards = [];
  s.runs = null;
  s.sampled = 0;
  s.sampleHost.replaceChildren();
  s.sampleHost.hidden = true;
  s.progress.hidden = true;
  s.form.hidden = false;
  s.dialog.element.querySelector(".dialog-foot .btn-primary")?.removeAttribute("hidden");
  paintWeight(s);
  s.verdict.textContent = errorText(error);
}

/**
 * Queue the job and follow it with progress and Cancel.
 * @param {Object} s - the state of the dialog.
 * @returns {Promise<boolean>} false: the dialog stays open to show the progress and the end.
 */
async function accept(s) {
  if (s.running) {
    return false;
  }
  s.running = true;
  s.dialog.element.querySelector(".dialog-foot .btn-primary")?.setAttribute("hidden", "");
  s.form.hidden = true;
  s.progress.hidden = false;
  const cancel = el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.evaluate.box.measure_cancel") });
  const line = el("p", { role: "status", "aria-live": "polite", text: runningText(s, "running") });
  const shown = { line, cancel };
  s.progress.replaceChildren(line, cancel);
  try {
    const job = await api(`${s.base}/suggestions/accept-likely`, { method: "POST", body: requestOf(s), quiet: true });
    cancel.addEventListener("click", () => stopJob(s, shown, job.id));
    const ended = await pollJob(job.id, (now) => paintRunning(s, shown, now), s.closing.signal);
    if (ended !== null) {
      showEnd(s, ended);
    }
  } catch (error) {
    if (error?.code === "sample_changed") {
      sampleAgain(s, error);
    } else {
      s.progress.replaceChildren(el("p", { class: "notice notice-error", role: "alert", text: errorText(error) }));
    }
  }
  s.running = false;
  return false;
}

/**
 * Stop the timer and the poll when the dialog closes, and tell the screen when the job wrote some boxes.
 * @param {Object} s - the state of the dialog.
 */
function onClose(s) {
  window.clearTimeout(s.boundTimer);
  s.closing.abort();
  if (s.result !== null) {
    s.onDone(s.result, s.undone);
  }
}

/**
 * Open the dialog of the batch.
 * @param {Object} options - how it works.
 * @param {string} options.base - the type path of the project (`/api/projects/{id}/types/{type}`).
 * @param {{task: number|null, job: number|null}|null} options.scope - the task and job being worked on, or null.
 * @param {{boxes: number, images: number}} options.likely - the Likely boxes (or masks and regions) and the images that
 *   have one.
 * @param {boolean} [options.shaped] - true for the segmentation type (masks and regions).
 * @param {boolean} [options.whole] - true for a type of a class of the whole image (one suggestion per image).
 * @param {Function} options.className - gives the name of a class by its id.
 * @param {Function} options.onDone - called when the dialog closes after the job wrote some boxes, with the result of
 *   the job (`accepted`, `images`, `written`) and true when the end of the dialog took it back (the screen reads again
 *   what is stored).
 * @param {boolean} [options.closeWhenDone] - true: a job that wrote everything closes the dialog at once (the screen
 *   says it, with an Undo); false: the end stays in the dialog.
 * @param {?{score: number, boxes: number, images: number}} [options.above] - "Accept all above": the score of the
 *   slider and the suggestions and images from it (boxes, masks and regions; no sample).
 * @returns {{element: HTMLDialogElement, close: Function}} the dialog.
 */
export function openBoxBatch({ base, scope, likely, className, onDone, shaped = false, whole = false, closeWhenDone = false, above = null }) {
  const s = createState({ base, scope, likely, className, onDone, shaped, whole, closeWhenDone, above });
  s.dialog = openDialog({
    title: above ? t(`${s.own}above.title`, { score: cutoffText(above.score) }) : t(`${s.own}title`),
    body: s.body,
    actions: [{ label: t("ui.boxbatch.accept"), kind: "primary", onClick: () => accept(s) }],
    onClose: () => onClose(s),
  });
  paintWeight(s);
  return s.dialog;
}
