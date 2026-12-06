/**
 * "Accept the likely" of the Label screen of boxes (design of issue #212): the dialog that accepts every Likely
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
 * and regions never teach this way).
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
 * Draw the crop of a sampled box, mask or region: the image around it, with the box outlined or the pixels tinted.
 * @param {{image_id: string, bbox: number[]}} item - the sampled suggestion (relative `[x, y, w, h]`).
 * @param {?string} maskUrl - the PNG of the suggestion (masks and regions), or null for a box.
 * @returns {HTMLCanvasElement} the canvas (it fills in when the thumbnail has loaded).
 */
function cropOf(item, maskUrl) {
  const canvas = el("canvas", { class: "batch-crop", width: String(CROP * 2), height: String(CROP * 2), "aria-hidden": "true" });
  const picture = new Image();
  picture.addEventListener("load", () => {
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
  });
  picture.src = `/api/images/${item.image_id}/thumb`;
  return canvas;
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
 * Open the dialog of the batch.
 * @param {Object} options - how it works.
 * @param {string} options.base - the type path of the project (`/api/projects/{id}/types/{type}`).
 * @param {{task: number|null, job: number|null}|null} options.scope - the task and job being worked on, or null.
 * @param {{boxes: number, images: number}} options.likely - the Likely boxes (or masks and regions) and the images that
 *   have one.
 * @param {boolean} [options.shaped] - true for the segmentation type (masks and regions).
 * @param {Function} options.className - gives the name of a class by its id.
 * @param {Function} options.onDone - called when the dialog closes after the job wrote some boxes (the screen
 *   starts again from what is stored).
 * @returns {{element: HTMLDialogElement, close: Function}} the dialog.
 */
export function openBoxBatch({ base, scope, likely, className, onDone, shaped = false }) {
  const own = shaped ? "ui.maskbatch." : "ui.boxbatch.";  // the words that name the thing; the rest is shared
  const query = new URLSearchParams(scope ? scopeQuery(scope) : {});
  const marks = new Map();  // the position in the sample to true (right) or false (wrong)
  const sampleHost = el("div", { class: "batch-sample", hidden: true });
  const verdict = el("p", { class: "batch-verdict", role: "status", "aria-live": "polite" });
  const example = el("input", { type: "checkbox", id: "batch-example" });
  const exampleRow = el("div", { class: "batch-example" }, el("span", { class: "batch-example-line" }, example, el("label", { for: "batch-example", text: t("ui.boxbatch.example") })), el("p", { class: "muted", text: t("ui.boxbatch.example_hint") }));
  const openSample = el("button", { type: "button", class: "btn btn-primary", text: t(`${own}sample`, { count: Math.min(SAMPLE, likely.boxes) }), onclick: () => drawSample() });
  const progress = el("div", { class: "batch-progress", hidden: true });
  const form = el(
    "div",
    { class: "form batch-form" },
    el("p", { text: t(`${own}intro`, { boxes: formatNumber(likely.boxes), images: formatNumber(likely.images) }) }),
    el("p", { class: "muted", text: t(`${own}note`) }),
    openSample,
    sampleHost,
    ...(shaped ? [] : [exampleRow]),
    verdict,
  );
  const body = el("div", { class: "batch-dialog" }, form, progress);
  let running = false;
  let boundTimer = null;
  let sampled = 0;
  let written = false;

  /**
   * Say how rare the wrong boxes may still be, from the boxes marked so far.
   * @returns {Promise<void>} resolves when the sentence is on screen.
   */
  async function paintVerdict() {
    const checked = marks.size;
    const wrong = [...marks.values()].filter((right) => !right).length;
    if (checked === 0) {
      verdict.textContent = sampled > 0 ? t(`${own}bound.none`) : "";
      return;
    }
    try {
      const out = await api(`${base}/suggestions/bound?checked=${checked}&wrong=${wrong}`, { quiet: true });
      if (marks.size !== checked) {
        return;  // another mark came in: its answer paints
      }
      verdict.textContent = wrong === 0 ? t("ui.boxbatch.bound.right", { n: checked, k: out.k }) : t("ui.boxbatch.bound.wrong", { w: wrong, n: checked, k: out.k });
    } catch (error) {
      verdict.textContent = errorText(error);
    }
  }

  /**
   * Give the weight to the two buttons: opening the sample is the main step until a box is marked, then accepting is.
   */
  function paintWeight() {
    const marked = marks.size > 0;
    openSample.classList.toggle("btn-primary", !marked);
    openSample.classList.toggle("btn-secondary", marked);
    const accepting = dialog.element.querySelector(".dialog-foot .btn");
    accepting?.classList.toggle("btn-primary", marked);
    accepting?.classList.toggle("btn-secondary", !marked);
  }

  /**
   * Mark a sampled box right or wrong and say what that means for the batch.
   * @param {number} place - the position in the sample.
   * @param {boolean} right - true for right.
   * @param {HTMLElement} card - the card of the box.
   */
  function mark(place, right, card) {
    marks.set(place, right);
    for (const button of card.querySelectorAll("button")) {
      button.setAttribute("aria-pressed", String((button.dataset.right === "true") === right));
    }
    card.dataset.mark = right ? "right" : "wrong";
    paintWeight();
    window.clearTimeout(boundTimer);
    boundTimer = window.setTimeout(paintVerdict, 120);
  }

  /**
   * Draw one card of the sample: the crop, the class and the two buttons.
   * @param {Object} item - the sampled box.
   * @param {number} place - its position in the sample.
   * @returns {HTMLElement} the card.
   */
  function cardOf(item, place) {
    const card = el("li", { class: "batch-card" });
    const right = el("button", { type: "button", class: "btn btn-secondary btn-sm", "aria-pressed": "false", text: t("ui.boxbatch.right"), onclick: () => mark(place, true, card) });
    const wrong = el("button", { type: "button", class: "btn btn-secondary btn-sm", "aria-pressed": "false", text: t("ui.boxbatch.wrong"), onclick: () => mark(place, false, card) });
    right.dataset.right = "true";
    wrong.dataset.right = "false";
    card.append(cropOf(item, shaped ? `${base}/suggestions/${item.image_id}/masks/${item.id}.png` : null), el("span", { class: "batch-class", text: className(item.class_id) }), el("span", { class: "batch-buttons" }, right, wrong));
    return card;
  }

  /**
   * Open the sample: the seeded draw of 30 Likely boxes, class by class.
   * @returns {Promise<void>} resolves when the cards are shown.
   */
  async function drawSample() {
    openSample.disabled = true;
    try {
      const params = new URLSearchParams(query);
      params.set("level", "likely");
      params.set("n", String(SAMPLE));
      params.set("seed", String(Math.floor(Math.random() * 1_000_000)));
      const out = await api(`${base}/suggestions/sample?${params}`, { quiet: true });
      marks.clear();
      paintWeight();
      const drawn = shaped ? out.masks : out.boxes;
      sampled = drawn.length;
      sampleHost.hidden = false;
      sampleHost.replaceChildren(
        el("p", { class: "muted", text: drawn.length === 0 ? t(`${own}sample_empty`) : t(`${own}sample_note`, { count: drawn.length }) }),
        el("ul", { class: "batch-grid" }, ...drawn.map(cardOf)),
      );
      await paintVerdict();
    } catch (error) {
      sampleHost.hidden = false;
      sampleHost.replaceChildren(el("p", { class: "notice notice-error", role: "alert", text: errorText(error) }));
    } finally {
      openSample.disabled = false;
    }
  }

  /**
   * Show the end of the job: how many boxes were accepted and which images were left out and why.
   * @param {Object} job - the finished job.
   */
  function showEnd(job) {
    if (job.state === "failed") {
      progress.replaceChildren(el("p", { class: "notice notice-error", role: "alert", text: job.error_code ? codeText(job.error_code, job.error_params) : t(`${own}failed`) }));
      return;
    }
    const result = job.result ?? {};
    const text = t(result.cancelled ? `${own}stopped` : `${own}done`, { boxes: formatNumber(result.accepted ?? 0), images: formatNumber(result.images ?? 0) });
    const skipped = result.skipped ?? [];
    progress.replaceChildren(el("p", { role: "status", text }));
    if (skipped.length > 0) {
      progress.append(el("p", { class: "muted", text: t("ui.boxbatch.skipped", { count: skipped.length }) }), el("ul", { class: "refused-list" }, ...reasonLines(skipped).map((line) => el("li", { text: line }))));
    }
    written = written || (result.accepted ?? 0) > 0;
  }

  /**
   * Queue the job and follow it with progress and Cancel.
   * @returns {Promise<boolean>} false: the dialog stays open to show the progress and the end.
   */
  async function accept() {
    if (running) {
      return false;
    }
    running = true;
    dialog.element.querySelector(".dialog-foot .btn-primary")?.setAttribute("hidden", "");
    form.hidden = true;
    progress.hidden = false;
    const cancel = el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.evaluate.box.measure_cancel") });
    const line = el("p", { role: "status", "aria-live": "polite", text: t(`${own}running`) });
    progress.replaceChildren(line, cancel);
    try {
      const request = shaped ? {} : { use_as_example: example.checked };
      if (scope?.task) {
        request.task = scope.task;
        if (scope.job) {
          request.job = scope.job;
        }
      }
      const job = await api(`${base}/suggestions/accept-likely`, { method: "POST", body: request, quiet: true });
      cancel.addEventListener("click", async () => {
        cancel.disabled = true;
        try {
          await api(`/api/jobs/${job.id}/cancel`, { method: "POST", quiet: true });
        } catch (error) {
          /* the job may have ended meanwhile: the poll shows how */
        }
      });
      const ended = await pollJob(job.id, (now) => {
        const total = now.progress?.total ?? 0;
        line.textContent = total > 0 ? t(`${own}running_of`, { done: formatNumber(now.progress.done), total: formatNumber(total) }) : t(`${own}running`);
      }, closing.signal);
      if (ended !== null) {
        showEnd(ended);
      }
    } catch (error) {
      progress.replaceChildren(el("p", { class: "notice notice-error", role: "alert", text: errorText(error) }));
    }
    running = false;
    return false;
  }

  const closing = new AbortController();
  const dialog = openDialog({
    title: t(`${own}title`),
    body,
    actions: [{ label: t("ui.boxbatch.accept"), kind: "primary", onClick: accept }],
    onClose: () => {
      window.clearTimeout(boundTimer);
      closing.abort();
      if (written) {
        onDone();
      }
    },
  });
  paintWeight();
  return dialog;
}
