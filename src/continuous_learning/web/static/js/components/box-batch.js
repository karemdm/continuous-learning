/**
 * "Accept the likely" of the Label screen of boxes: the dialog that accepts every Likely
 * suggested box of the scope as it is, after a person checked a sample.
 *
 * The dialog counts the boxes and images, opens a seeded sample of 30 boxes (class by class, cropped from the image)
 * that the person marks right or wrong, and says how rare the wrong ones may still be ("30 of 30 right: up to about
 * 1 in 10 may still be wrong", the `k` comes from the core). Then "Accept as they are" queues a light job (progress,
 * Cancel); the boxes become `accepted_batch`, which is not an example, unless the person ticks "Also use as examples".
 * Images the job could not write are listed with the reason. Nothing is ever called safe.
 *
 * The same dialog serves the segmentation type (`shaped`): the sample is of masks and regions, each crop shows the
 * pixels of the suggestion tinted over the image, the words say masks, and there is no "Also use as examples" (masks
 * and regions never teach this way). It also serves the types of a class of the whole image (`whole`): the sample
 * shows the images with their suggested class, and there is no "Also use as examples" either.
 * @module components/box-batch
 */

import { api, codeText, errorText } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { pollJob } from "../shell/poll.js";
import { scopeQuery } from "./scope-bar.js";

const SAMPLE = 30;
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
  const { scope, likely, shaped, whole } = options;
  const own = whole ? "ui.boxbatch.class." : shaped ? "ui.maskbatch." : "ui.boxbatch.";  // the words that name the thing; the rest is shared
  const s = { ...options, own, query: new URLSearchParams(scope ? scopeQuery(scope) : {}), marks: new Map(), running: false, boundTimer: null, sampled: 0, written: false, closing: new AbortController(), dialog: null };
  s.sampleHost = el("div", { class: "batch-sample", hidden: true });
  s.verdict = el("p", { class: "batch-verdict", role: "status", "aria-live": "polite" });
  s.example = el("input", { type: "checkbox", id: "batch-example" });
  const exampleRow = el("div", { class: "batch-example" }, el("span", { class: "batch-example-line" }, s.example, el("label", { for: "batch-example", text: t("ui.boxbatch.example") })), el("p", { class: "muted", text: t("ui.boxbatch.example_hint") }));
  s.openSample = el("button", { type: "button", class: "btn btn-primary", text: t(`${own}sample`, { count: Math.min(SAMPLE, likely.boxes) }), onclick: () => drawSample(s) });
  s.progress = el("div", { class: "batch-progress", hidden: true });
  s.form = el(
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
 * Say how rare the wrong boxes may still be, from the boxes marked so far.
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
    const out = await api(`${s.base}/suggestions/bound?checked=${checked}&wrong=${wrong}`, { quiet: true });
    if (s.marks.size !== checked) {
      return;  // another mark came in: its answer paints
    }
    s.verdict.textContent = wrong === 0 ? t("ui.boxbatch.bound.right", { n: checked, k: out.k }) : t("ui.boxbatch.bound.wrong", { w: wrong, n: checked, k: out.k });
  } catch (error) {
    s.verdict.textContent = errorText(error);
  }
}

/**
 * Give the weight to the two buttons: opening the sample is the main step until a box is marked, then accepting is.
 * @param {Object} s - the state of the dialog.
 */
function paintWeight(s) {
  const marked = s.marks.size > 0;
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
  paintWeight(s);
  window.clearTimeout(s.boundTimer);
  s.boundTimer = window.setTimeout(() => paintVerdict(s), 120);
}

/**
 * Draw one card of the sample: the crop, the class and the two buttons.
 * @param {Object} s - the state of the dialog.
 * @param {Object} item - the sampled box.
 * @param {number} place - its position in the sample.
 * @returns {HTMLElement} the card.
 */
function cardOf(s, item, place) {
  const card = el("li", { class: "batch-card" });
  const right = el("button", { type: "button", class: "btn btn-secondary btn-sm", "aria-pressed": "false", text: t("ui.boxbatch.right"), onclick: () => mark(s, place, true, card) });
  const wrong = el("button", { type: "button", class: "btn btn-secondary btn-sm", "aria-pressed": "false", text: t("ui.boxbatch.wrong"), onclick: () => mark(s, place, false, card) });
  right.dataset.right = "true";
  wrong.dataset.right = "false";
  const picture = s.whole ? wholeOf(item) : cropOf(item, s.shaped ? `${s.base}/suggestions/${item.image_id}/masks/${item.id}.png` : null);
  card.append(picture, el("span", { class: "batch-class", text: s.className(item.class_id) }), el("span", { class: "batch-buttons" }, right, wrong));
  return card;
}

/**
 * Open the sample: the seeded draw of 30 Likely boxes, class by class.
 * @param {Object} s - the state of the dialog.
 * @returns {Promise<void>} resolves when the cards are shown.
 */
async function drawSample(s) {
  s.openSample.disabled = true;
  try {
    const params = new URLSearchParams(s.query);
    params.set("level", "likely");
    params.set("n", String(SAMPLE));
    params.set("seed", String(Math.floor(Math.random() * 1_000_000)));
    const out = await api(`${s.base}/suggestions/sample?${params}`, { quiet: true });
    s.marks.clear();
    paintWeight(s);
    const drawn = s.shaped ? out.masks : out.boxes;
    s.sampled = drawn.length;
    s.sampleHost.hidden = false;
    s.sampleHost.replaceChildren(
      el("p", { class: "muted", text: drawn.length === 0 ? t(`${s.own}sample_empty`) : t(`${s.own}sample_note`, { count: drawn.length }) }),
      el("ul", { class: "batch-grid" }, ...drawn.map((item, place) => cardOf(s, item, place))),
    );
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
  const text = t(result.cancelled ? `${s.own}stopped` : `${s.own}done`, { boxes: formatNumber(result.accepted ?? 0), images: formatNumber(result.images ?? 0) });
  const skipped = result.skipped ?? [];
  s.progress.replaceChildren(el("p", { role: "status", text }));
  if (skipped.length > 0) {
    s.progress.append(el("p", { class: "muted", text: t("ui.boxbatch.skipped", { count: skipped.length }) }), el("ul", { class: "refused-list" }, ...reasonLines(skipped).map((line) => el("li", { text: line }))));
  }
  s.written = s.written || (result.accepted ?? 0) > 0;
}

/**
 * Ask the server to stop the job.
 * @param {HTMLButtonElement} cancel - the Cancel button.
 * @param {string} id - the job.
 * @returns {Promise<void>} resolves when the server answered.
 */
async function cancelJob(cancel, id) {
  cancel.disabled = true;
  try {
    await api(`/api/jobs/${id}/cancel`, { method: "POST", quiet: true });
  } catch (error) {
    /* the job may have ended meanwhile: the poll shows how */
  }
}

/**
 * Say how far the job is.
 * @param {Object} s - the state of the dialog.
 * @param {HTMLElement} line - the line of the progress.
 * @param {Object} now - the job as the poll read it.
 */
function paintRunning(s, line, now) {
  const total = now.progress?.total ?? 0;
  line.textContent = total > 0 ? t(`${s.own}running_of`, { done: formatNumber(now.progress.done), total: formatNumber(total) }) : t(`${s.own}running`);
}

/**
 * Give the body of the request of the job: the example choice and the task and job worked on.
 * @param {Object} s - the state of the dialog.
 * @returns {Object} the body.
 */
function requestOf(s) {
  const request = s.shaped || s.whole ? {} : { use_as_example: s.example.checked };
  if (s.scope?.task) {
    request.task = s.scope.task;
    if (s.scope.job) {
      request.job = s.scope.job;
    }
  }
  return request;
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
  const line = el("p", { role: "status", "aria-live": "polite", text: t(`${s.own}running`) });
  s.progress.replaceChildren(line, cancel);
  try {
    const job = await api(`${s.base}/suggestions/accept-likely`, { method: "POST", body: requestOf(s), quiet: true });
    cancel.addEventListener("click", () => cancelJob(cancel, job.id));
    const ended = await pollJob(job.id, (now) => paintRunning(s, line, now), s.closing.signal);
    if (ended !== null) {
      showEnd(s, ended);
    }
  } catch (error) {
    s.progress.replaceChildren(el("p", { class: "notice notice-error", role: "alert", text: errorText(error) }));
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
  if (s.written) {
    s.onDone();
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
 * @param {Function} options.onDone - called when the dialog closes after the job wrote some boxes (the screen
 *   starts again from what is stored).
 * @returns {{element: HTMLDialogElement, close: Function}} the dialog.
 */
export function openBoxBatch({ base, scope, likely, className, onDone, shaped = false, whole = false }) {
  const s = createState({ base, scope, likely, className, onDone, shaped, whole });
  s.dialog = openDialog({
    title: t(`${s.own}title`),
    body: s.body,
    actions: [{ label: t("ui.boxbatch.accept"), kind: "primary", onClick: () => accept(s) }],
    onClose: () => onClose(s),
  });
  paintWeight(s);
  return s.dialog;
}
