/**
 * Drawing of click-to-segment: the strip, the markers, the preview, the candidates and the pill.
 * @module components/shapes/sam-paint
 */

import { quietly } from "../../shell/api.js";
import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { writeSetting } from "../../shell/store.js";
import { channels } from "./mask-layer.js";
import { unpack } from "./mask-pixels.js";
import { ENGINE_KEY, PREVIEW_ALPHA, THUMB_PX } from "./sam-config.js";
import { candidateHint, candidateKey, placeBeside, preparingText } from "./sam-helpers.js";
import { prepare } from "./sam-job.js";

/**
 * Tell whether the tool takes the pointer.
 * @param {Object} s - the state of the editor.
 * @returns {boolean} true while it is the tool.
 */
export function active(s) {
  return s.tool === "segment" && s.service !== null;
}

/**
 * Write one button of the picker: the name of the network, a chip only when its weights are for research alone (the
 * licence of the others is in the settings of the models), and "Not installed" when the ML environment lacks its
 * component (choosing it then offers the install).
 * @param {Object} s - the state of the editor.
 * @param {Object} item - a network of `GET /api/ml/sam/engines`.
 * @returns {HTMLElement} the button.
 */
function engineButton(s, item) {
  const missing = item.installed === false;
  const chip = item.research_only ? el("span", { class: "sam-engine-licence is-restricted", text: item.licence }) : null;
  const note = missing ? el("span", { class: "sam-engine-missing", text: t("ui.sam.engine.not_installed") }) : null;
  return el("button", { type: "button", class: `segmented-btn sam-engine${missing ? " is-missing" : ""}`, "data-engine": item.component, "aria-pressed": String(item.component === s.engine) }, el("span", { text: t(`ui.sam.engine.${item.component}`) }), chip, note);
}

/**
 * Write the picker of the network: one button per network (`engineButton`).
 * @param {Object} s - the state of the editor.
 */
export function paintEngines(s) {
  s.enginePicker.hidden = s.engines.length < 2;
  s.enginePicker.setAttribute("aria-label", t("ui.sam.engine.label"));
  s.enginePicker.replaceChildren(...s.engines.map((item) => engineButton(s, item)));
}

/**
 * Switch the network (the embeddings of the other one do not apply): prepare the image on screen again, the
 * points stay and are decoded by the new network when it is ready.
 * @param {Object} s - the state of the editor.
 * @param {string} next - the component id.
 */
export function setEngine(s, next) {
  s.engine = next;
  writeSetting(ENGINE_KEY, s.engine);
  window.clearTimeout(s.pollTimer);
  const running = s.job;
  s.job = null;
  if (running) {
    quietly(s.service.cancel(running.id));
  }
  s.ready.clear();
  s.candidates = [];
  s.asked += 1;
  s.status = "idle";
  paintEngines(s);
  paint(s);
  prepare(s, false);
}

/**
 * Write the option strip.
 * @param {Object} s - the state of the editor.
 */
export function paintOptions(s) {
  s.options.hidden = !active(s);
  s.options.setAttribute("aria-label", t("ui.sam.options"));
  s.surface.classList.toggle("is-sam-busy", active(s) && (s.status === "preparing" || s.slow || s.tracing));
  s.signButton.hidden = !s.host.coarse();
  s.signButton.textContent = t(s.negative ? "ui.sam.sign.negative" : "ui.sam.sign.positive");
  s.signButton.setAttribute("aria-pressed", String(s.negative));
  s.signButton.title = t("ui.sam.sign.hint");
  s.acceptButton.textContent = t("ui.sam.accept");
  s.acceptButton.title = t("ui.sam.accept_hint");
  s.acceptButton.disabled = s.candidates.length === 0 || s.tracing;
  s.discardButton.textContent = t("ui.sam.discard");
  s.discardButton.title = t("ui.sam.discard_hint");
  s.discardButton.disabled = s.points.length === 0 && s.box === null;
  const text = s.failure ?? "";  // a wait or a wide mask is said in the hint under the image, which never moves it
  s.strip.textContent = text;
  s.strip.title = text;
  s.strip.hidden = text === "";
  s.strip.classList.toggle("is-error", s.failure !== null);
  s.retryButton.hidden = s.status !== "failed";  // a missing component is installed, not tried again
  s.installSlot.hidden = s.status !== "missing";
  s.regionButton.hidden = !s.host.hasRegion();
  s.regionButton.textContent = t("ui.sam.region.use");
  s.regionButton.title = t("ui.sam.region.hint");
  s.retryButton.textContent = t("ui.retry");
}

/**
 * Write the pill of the encoder.
 * @param {Object} s - the state of the editor.
 */
function paintPill(s) {
  s.pill.hidden = !active(s) || s.status !== "preparing";
  const ahead = s.job?.ahead ?? 0;
  const text = s.downloading && ahead === 0 ? { key: "ui.sam.preparing.download", params: {} } : preparingText(s.seconds, ahead);
  s.pillText.textContent = t(text.key, text.params);
  s.pillRuns.hidden = ahead === 0;
  s.pillRuns.textContent = t("ui.sam.preparing.activity");
  s.pillCancel.textContent = t("ui.sam.cancel");
  s.pillCancel.hidden = s.job === null;
}

/**
 * Tell whether the list of candidates is open: two candidates or more, each with its picture.
 * @param {Object} s - the state of the editor.
 * @returns {boolean} true while it is on screen.
 */
function popoverOpen(s) {
  return active(s) && s.candidates.length >= 2 && s.candidates.every((item) => item.bits);
}

/**
 * Draw the points as markers: a circle with a plus or a diamond with a minus, hollow while the image is prepared. The
 * hint "click to remove" stays off while the list of candidates is open and on the point just placed.
 * @param {Object} s - the state of the editor.
 */
export function paintMarkers(s) {
  const waiting = s.status !== "ready" || s.slow;
  const quiet = popoverOpen(s);
  s.markers.replaceChildren(...s.points.map((item, index) => {
    const marker = el("button", {
      type: "button",
      class: `sam-marker ${item.positive ? "is-positive" : "is-negative"}${waiting ? " is-waiting" : ""}`,
      "data-index": String(index),
      "aria-label": t(item.positive ? "ui.sam.marker.positive" : "ui.sam.marker.negative", { index: formatNumber(index + 1), total: formatNumber(s.points.length) }),
      title: quiet || (s.fresh && index === s.points.length - 1) ? null : t("ui.sam.marker.remove"),
    }, el("span", { class: "sam-glyph", "aria-hidden": "true", text: item.positive ? "+" : "−" }));
    marker.style.left = `${item.point[0] * 100}%`;
    marker.style.top = `${item.point[1] * 100}%`;
    marker.hidden = !active(s);
    return marker;
  }));
  const shown = s.gesture?.box ?? s.box;
  s.boxMark.hidden = !active(s) || !shown;
  if (shown) {
    s.boxMark.style.left = `${shown[0] * 100}%`;
    s.boxMark.style.top = `${shown[1] * 100}%`;
    s.boxMark.style.width = `${(shown[2] - shown[0]) * 100}%`;
    s.boxMark.style.height = `${(shown[3] - shown[1]) * 100}%`;
  }
}

/**
 * Draw the current candidate on the preview canvas: the class colour at half opacity and its edge solid.
 * @param {Object} s - the state of the editor.
 */
function paintPreview(s) {
  const item = s.candidates[s.chosen];
  s.preview.hidden = !active(s) || !item?.bits;
  if (s.preview.hidden) {
    return;
  }
  const grid = s.layer.grid();
  s.preview.width = grid.width;
  s.preview.height = grid.height;
  const context = s.preview.getContext("2d");
  const [r, g, b] = channels(s.host.classOf(s.host.currentClass()?.id)?.color ?? s.host.currentClass()?.color ?? "#808080");
  const bits = item.bits;
  const values = unpack(bits);
  const picture = context.createImageData(bits.w, bits.h);
  for (let row = 0; row < bits.h; row += 1) {
    for (let column = 0; column < bits.w; column += 1) {
      const index = row * bits.w + column;
      if (!values[index]) {
        continue;
      }
      const edge = row === 0 || column === 0 || row === bits.h - 1 || column === bits.w - 1
        || !values[index - 1] || !values[index + 1] || !values[index - bits.w] || !values[index + bits.w];
      picture.data.set([r, g, b, edge ? 255 : Math.round(255 * PREVIEW_ALPHA)], index * 4);
    }
  }
  context.putImageData(picture, bits.x, bits.y);
}

/**
 * Draw the thumbnail of a candidate: the crop of the image around the masks with the mask on it.
 * @param {Object} s - the state of the editor.
 * @param {HTMLCanvasElement} canvas - the thumbnail.
 * @param {Object} bits - the bits of the candidate.
 * @param {Object} around - the box that holds every candidate, on the grid.
 */
function drawThumb(s, canvas, bits, around) {
  canvas.width = THUMB_PX;
  canvas.height = THUMB_PX;
  const context = canvas.getContext("2d");
  const grid = s.layer.grid();
  const side = Math.max(around.w, around.h, 1);
  const x = around.x + around.w / 2 - side / 2;
  const y = around.y + around.h / 2 - side / 2;
  const picture = s.host.picture();
  if (picture?.naturalWidth) {
    const sx = picture.naturalWidth / grid.width;
    const sy = picture.naturalHeight / grid.height;
    context.drawImage(picture, x * sx, y * sy, side * sx, side * sy, 0, 0, THUMB_PX, THUMB_PX);
  }
  const tint = document.createElement("canvas");
  tint.width = grid.width;
  tint.height = grid.height;
  const color = s.host.classOf(s.host.currentClass()?.id)?.color ?? s.host.currentClass()?.color ?? "#808080";
  tint.getContext("2d").drawImage(s.layer.tinted(bits, color), bits.x, bits.y);
  context.globalAlpha = 0.6;
  context.drawImage(tint, x, y, side, side, 0, 0, THUMB_PX, THUMB_PX);
  context.globalAlpha = 1;
}

/**
 * Build the button of one candidate in the popover: its thumbnail, its name and the mark of the best guess.
 * @param {Object} s - the state of the editor.
 * @param {Object} item - the candidate.
 * @param {number} index - its place.
 * @param {{x: number, y: number, w: number, h: number}} around - the box that holds every candidate.
 * @returns {HTMLElement} the button.
 */
function candidateButton(s, item, index, around) {
  const thumb = el("canvas", { class: "sam-thumb", "aria-hidden": "true" });
  drawThumb(s, thumb, item.bits, around);
  const name = t(candidateKey(index, s.candidates.length));
  const button = el("button", {
    type: "button",
    class: "sam-candidate",
    role: "radio",
    "aria-checked": String(index === s.chosen),
    "data-index": String(index),
    title: t(candidateHint(index, s.candidates.length)),
  }, thumb, el("span", { class: "sam-candidate-name", text: `${formatNumber(index + 1)} ${name}` }));
  if (index === s.best) {
    button.append(el("span", { class: "sam-best", text: t("ui.sam.best") }));
  }
  return button;
}

/**
 * Write the popover of the candidates next to the last point (closed with fewer than two candidates).
 * @param {Object} s - the state of the editor.
 */
function paintPopover(s) {
  s.popover.hidden = !popoverOpen(s);
  if (s.popover.hidden) {
    return;
  }
  const around = s.candidates.map((item) => ({ x: item.bits.x, y: item.bits.y, w: item.bits.w, h: item.bits.h })).reduce((a, b) => {
    const x = Math.min(a.x, b.x);
    const y = Math.min(a.y, b.y);
    return { x, y, w: Math.max(a.x + a.w, b.x + b.w) - x, h: Math.max(a.y + a.h, b.y + b.h) - y };
  });
  s.popoverList.setAttribute("aria-label", t("ui.sam.candidates"));
  s.popoverList.replaceChildren(...s.candidates.map((item, index) => candidateButton(s, item, index, around)));
  placePopover(s, around);
}

/**
 * Give the box that holds some rectangles, relative to the frame.
 * @param {Array<{left: number, top: number, right: number, bottom: number}>} rects - on screen.
 * @param {DOMRect} outer - the frame on screen.
 * @returns {{left: number, top: number, right: number, bottom: number}} in pixels from the top left of the frame.
 */
function unionOf(rects, outer) {
  return {
    left: Math.min(...rects.map((item) => item.left)) - outer.left,
    right: Math.max(...rects.map((item) => item.right)) - outer.left,
    top: Math.min(...rects.map((item) => item.top)) - outer.top,
    bottom: Math.max(...rects.map((item) => item.bottom)) - outer.top,
  };
}

/**
 * Put the popover beside the object (the box of the candidates) and the prompts, inside the frame (`placeBeside`);
 * when the object fills the frame, beside the prompts alone, so it does not hide the points that were just clicked.
 * @param {Object} s - the state of the editor.
 * @param {{x: number, y: number, w: number, h: number}} around - the box that holds every candidate, on the grid.
 */
function placePopover(s, around) {
  const frame = s.host.frame;
  const prompts = [...s.markers.children, ...(s.boxMark.hidden ? [] : [s.boxMark])].map((item) => item.getBoundingClientRect());
  const canvas = s.preview.getBoundingClientRect();
  const object = [...prompts];
  if (canvas.width > 0 && s.preview.width > 0) {
    const sx = canvas.width / s.preview.width;
    const sy = canvas.height / s.preview.height;
    const left = canvas.left + around.x * sx;
    const top = canvas.top + around.y * sy;
    object.push({ left, top, right: left + around.w * sx, bottom: top + around.h * sy });
  }
  if (!frame || object.length === 0) {
    return;
  }
  const outer = frame.getBoundingClientRect();
  const marks = prompts.length > 0 ? [unionOf(object, outer), unionOf(prompts, outer)] : [unionOf(object, outer)];
  const size = { width: s.popover.offsetWidth || 3 * (THUMB_PX + 16), height: s.popover.offsetHeight || THUMB_PX + 48 };
  const place = placeBeside(marks, size, outer);
  s.popover.style.left = `${place.left}px`;
  s.popover.style.top = `${place.top}px`;
}

/**
 * Tell the screen whether the encoding of the next image is cached (it shows "Next image ready" near the counter).
 * It is only said for the tool on screen, and it goes when the next image changes or its encoding fails.
 * @param {Object} s - the state of the editor.
 */
function paintNext(s) {
  const now = active(s) && s.nextId !== null && s.ready.has(s.nextId);
  if (now !== s.nextShown) {
    s.nextShown = now;
    s.host.nextReady(now);
  }
}

/**
 * Draw everything of the tool again.
 * @param {Object} s - the state of the editor.
 */
export function paint(s) {
  paintNext(s);
  paintMarkers(s);
  paintPreview(s);
  paintPopover(s);
  paintPill(s);
  paintOptions(s);
  s.host.paintHud();
}

/**
 * Choose a candidate.
 * @param {Object} s - the state of the editor.
 * @param {number} index - its place.
 */
export function choose(s, index) {
  if (index < 0 || index >= s.candidates.length) {
    return;
  }
  s.chosen = index;
  paint(s);
  s.host.say(candidateKey(index, s.candidates.length), {});
}
