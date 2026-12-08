/**
 * Click-to-segment (`S`) of the segmentation types (issue #227, design of issue #203 sections 4, 9 and 12). The
 * polygon editor (`polygon-editor.js`) makes it like the brush and hands it the shapes and the mask layer.
 *
 * A click adds a positive point, a right click or `Alt+click` a negative one (on a finger, the +/- toggle of the
 * option strip), a drag over 4 px draws a box; points and a box combine to refine. Each change asks the server for
 * masks (`POST .../ml/sam/decode`, SAM 2.1 in a warm worker): one or two prompts give three candidates, smallest
 * first ("Part", "Piece", "Whole"), shown in a popover; `,` and `.` walk them; "Best guess" marks the one the
 * network rates highest, only when it rated them all. The current candidate is a preview on the canvas, never a
 * label: Enter (or Accept) keeps it as a mask of the person, Esc drops the prompts, Backspace removes the last one.
 * A label of the person is never changed: an accepted mask is a new object.
 *
 * The encoder runs once per image (`POST .../ml/sam/prepare`, a job on the device lane): while it runs a pill says
 * so, with Cancel; clicks wait as hollow markers and are decoded when it is done. The next image is prepared ahead.
 * @module components/shapes/mask-sam
 */

import { errorText } from "../../shell/api.js";
import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { readSetting, writeSetting } from "../../shell/store.js";
import { channels } from "./mask-layer.js";
import { bitsExtent, unpack } from "./mask-pixels.js";
import { simplifyOutline, TOLERANCE_DEFAULT } from "./polygon-convert.js";
import { withRings } from "./polygon-geometry.js";

/** A pointer that moves more than this many screen pixels draws a box instead of a point. */
const DRAG_PX = 4;
/** A mask over this share of the image shows the strip "This covers almost the whole image". */
const WIDE_SHARE = 0.8;
/** How long a mask may take before the tool says it is still computing, ms. */
const SLOW_MS = 600;

/** How often the encoder job is asked about while an image is prepared, ms. */
const POLL_MS = 700;
/** The side of a candidate thumbnail, screen pixels. */
const THUMB_PX = 64;
/** The text keys of the names of three candidates, by area. */
const NAMES = ["ui.sam.candidate.part", "ui.sam.candidate.piece", "ui.sam.candidate.whole"];
const MODE_KEY = "sam_mode";
/** The setting that says what an accepted candidate becomes: `mask` or `polygon` (issue #710). */
const KEEP_KEY = "sam_keep";
/** The setting that says which network segments: a component id (`sam21`, the default, or `mobilesam`, the fast mode). */
const ENGINE_KEY = "sam_engine";
const DEFAULT_ENGINE = "sam21";
/** The opacity of the preview fill (the design asks 50 %). */
const PREVIEW_ALPHA = 0.5;
const ENDED = new Set(["done", "failed", "cancelled", "interrupted"]);

/**
 * Tell whether a pointer moved far enough to be a drag.
 * @param {number[]} from - where it went down, screen `[x, y]`.
 * @param {number[]} to - where it is now, screen `[x, y]`.
 * @returns {boolean} true past `DRAG_PX`.
 */
export function isDrag(from, to) {
  return Math.hypot(to[0] - from[0], to[1] - from[1]) > DRAG_PX;
}

/**
 * Turn two corners into a box inside the image.
 * @param {number[]} a - a relative corner.
 * @param {number[]} b - the opposite one.
 * @returns {number[]} `[x0, y0, x1, y1]` between 0 and 1, the smaller corner first.
 */
export function relativeBox(a, b) {
  const clamp = (value) => Math.min(1, Math.max(0, value));
  return [clamp(Math.min(a[0], b[0])), clamp(Math.min(a[1], b[1])), clamp(Math.max(a[0], b[0])), clamp(Math.max(a[1], b[1]))];
}

/**
 * Give the text key of a candidate's name.
 * @param {number} index - its place, smallest first.
 * @param {number} count - how many there are.
 * @returns {string} "Part", "Piece" or "Whole" for three, "Mask" for one.
 */
export function candidateKey(index, count) {
  return count === NAMES.length ? NAMES[index] : "ui.sam.candidate.single";
}

/**
 * Move to the previous or next candidate, wrapping around.
 * @param {number} index - the one now.
 * @param {number} step - -1 or 1.
 * @param {number} count - how many there are.
 * @returns {number} the new place.
 */
export function stepCandidate(index, step, count) {
  return count > 0 ? (((index + step) % count) + count) % count : 0;
}

/**
 * Write the body of a decode.
 * @param {string} imageId - the image.
 * @param {Array<{point: number[], positive: boolean}>} points - the points, relative.
 * @param {number[]|null} box - the box, relative, or null.
 * @param {string} [component] - the network that decodes (`sam21` or `mobilesam`).
 * @returns {Object} `{image_id, points: [[x, y, label]], box?, component}`.
 */
export function decodeBody(imageId, points, box, component = DEFAULT_ENGINE) {
  const body = { image_id: imageId, component, points: points.map((item) => [item.point[0], item.point[1], item.positive ? 1 : 0]) };
  if (box) {
    body.box = box;
  }
  return body;
}

/**
 * Give the sentence of the pill while the encoder runs.
 * @param {number|null} seconds - the encoder time `bench` measured for this variant and device, or null.
 * @returns {{key: string, params: Object}} "about N s" only when it was measured.
 */
export function preparingText(seconds) {
  if (typeof seconds === "number" && seconds > 0) {
    return { key: "ui.sam.preparing.about", params: { seconds: formatNumber(Math.max(1, Math.round(seconds))) } };
  }
  return { key: "ui.sam.preparing.unknown", params: {} };
}

/**
 * Tell whether a mask covers almost the whole image.
 * @param {number} area - its share of the image (0 to 1).
 * @returns {boolean} true over `WIDE_SHARE`.
 */
export function isWide(area) {
  return area > WIDE_SHARE;
}

/**
 * Give the ids of several new objects: the next free id and the ones after it.
 * @param {string} first - the next free id (`o<n>`).
 * @param {number} count - how many are needed.
 * @returns {string[]} `count` ids, the first one `first`.
 */
export function idsFrom(first, count) {
  const start = Number(/^o(\d+)$/.exec(first)?.[1] ?? 0);
  return Array.from({ length: count }, (_, index) => (index === 0 ? first : `o${start + index}`));
}

/**
 * Turn the polygons the server traced from a candidate into the polygons of the person: simplified with the default
 * tolerance, each one holding its full outline and the tolerance (`outline`, `tolerance`) so Simplify can start again from it (issue #696).
 * @param {Array<{points: number[][], holes: number[][][]}>} traced - the polygons of the answer, relative.
 * @param {{width: number, height: number}} size - the image in pixels.
 * @param {string} classId - the class they take.
 * @param {string[]} ids - one id for each.
 * @returns {Object[]} the shapes, `kind: "polygon"`, `source: "human"`, with `outline`.
 */
export function polygonsOf(traced, size, classId, ids) {
  return traced.map((item, index) => {
    const outline = [item.points, ...item.holes];
    const rings = simplifyOutline(outline, TOLERANCE_DEFAULT, size);
    return { ...withRings({ id: ids[index], kind: "polygon", class_id: classId, source: "human" }, rings), outline, tolerance: TOLERANCE_DEFAULT };
  });
}

/**
 * Let go of a button the mouse pressed, so Enter and Esc still act on the candidate (a key press keeps the focus).
 * @param {MouseEvent} event - the click.
 * @param {HTMLElement} button - the button.
 */
export function letGo(event, button) {
  if (event.detail > 0) {
    button.blur();
  }
}

/**
 * Create the click-to-segment tool.
 * @param {Object} host - what the editor gives it.
 * @param {HTMLElement} host.surface - the surface of the shapes.
 * @param {HTMLElement|null} host.frame - the canvas element (the pill and the popover stay put while it zooms).
 * @param {Object} host.layer - the mask layer (`mask-layer.js`).
 * @param {Object|null} host.service - the calls to the server: `prepare(ids, consent)`, `decode(body)`,
 *   `job(id)`, `cancel(id)`, `outline(body)` (the polygons of a candidate), `consent(error)` (asks the person, resolves true to download) and `close()`; null
 *   when the screen has none (the tool then stays out of the rail).
 * @param {Function} host.shapes - gives the shapes now.
 * @param {Function} host.visible - gives the shapes that are not hidden.
 * @param {Function} host.currentClass - gives the class a new mask takes, or null.
 * @param {Function} host.classOf - gives the class of an id.
 * @param {Function} host.pixels - gives the bits of a mask (undefined while they are read, null when none).
 * @param {Function} host.toImage - turns a pointer into a relative point.
 * @param {Function} host.newId - gives a new id.
 * @param {Function} host.imageSize - gives the image in pixels, `{width, height}`.
 * @param {Function} host.hasRegion - tells whether the image has a suggested region to use.
 * @param {Function} host.useRegion - accepts the suggested region and moves to the brush.
 * @param {Function} host.nextReady - takes true when the encoding of the next image is cached, false when it is not.
 * @param {Function} host.commit - takes the new list of shapes, the kind of change and the id to select.
 * @param {Function} host.paintHud - writes the HUD again.
 * @param {Function} host.say - shows and says a short sentence (`key`, `params`).
 * @param {Function} host.coarse - tells whether a finger is the pointer.
 * @param {Function} host.picture - gives the image element on screen, or null (for the thumbnails).
 * @returns {Object} the tool: `options`, `setTool`, `active`, `busy`, `hud`, `setImage`, `accept`, `discard`,
 *   `removeLast`, `walk`, `escape`, `cancel`, `refresh` and `close`.
 */
export function createMaskSam(host) {
  const { surface, layer, service } = host;
  let tool = "select";
  let imageId = null;
  let nextId = null;
  /** `idle`, `preparing`, `ready` or `failed`, for the image on screen. */
  let status = "idle";
  let job = null;
  let seconds = null;
  let points = [];
  let box = null;
  let candidates = [];
  let chosen = 0;
  let best = null;
  let mode = readSetting(MODE_KEY, "points") === "box" ? "box" : "points";
  let negative = false;
  let keep = readSetting(KEEP_KEY, "mask") === "polygon" ? "polygon" : "mask";
  /** The networks the server offers (`{component, label, licence, research_only}`) and the one in use. */
  let engines = [];
  let engine = readSetting(ENGINE_KEY, DEFAULT_ENGINE);
  /** True while the outline of the candidate being kept as a polygon is asked from the server. */
  let tracing = false;
  let gesture = null;
  /** Counts the decodes: an answer older than the last request is dropped. */
  let asked = 0;
  let slow = false;
  let pollTimer = 0;
  let failure = null;
  /** What the screen was last told about the next image, so it hears only a change. */
  let nextShown = false;
  const ready = new Set();

  const markers = el("div", { class: "sam-markers" });
  const boxMark = el("span", { class: "sam-box", hidden: true, "aria-hidden": "true" });
  const preview = el("canvas", { class: "sam-preview", hidden: true, "aria-hidden": "true" });
  surface.append(preview, boxMark, markers);

  const pointsButton = el("button", { type: "button", class: "segmented-btn sam-mode", "data-mode": "points" });
  const boxButton = el("button", { type: "button", class: "segmented-btn sam-mode", "data-mode": "box" });
  const modes = el("div", { class: "segmented sam-modes", role: "group" }, pointsButton, boxButton);
  const keepMask = el("button", { type: "button", class: "segmented-btn sam-keep-btn", "data-keep": "mask" });
  const keepPolygon = el("button", { type: "button", class: "segmented-btn sam-keep-btn", "data-keep": "polygon" });
  const keeps = el("div", { class: "segmented sam-keeps", role: "group" }, keepMask, keepPolygon);
  const enginePicker = el("div", { class: "segmented sam-engines", role: "group", hidden: true });
  const signButton = el("button", { type: "button", class: "btn btn-secondary btn-sm sam-sign", "aria-pressed": "false" });
  const acceptButton = el("button", { type: "button", class: "btn btn-primary btn-sm sam-accept", disabled: true });
  const discardButton = el("button", { type: "button", class: "btn btn-secondary btn-sm sam-discard", disabled: true });
  const strip = el("span", { class: "sam-strip", role: "status", hidden: true });
  const retryButton = el("button", { type: "button", class: "btn btn-secondary btn-sm sam-retry", hidden: true });
  const regionButton = el("button", { type: "button", class: "btn btn-link btn-sm sam-region", hidden: true });
  const options = el("div", { class: "sam-options", hidden: true }, modes, keeps, enginePicker, signButton, acceptButton, discardButton, strip, retryButton, regionButton);

  const pillText = el("span", { class: "sam-pill-text" });
  const pillCancel = el("button", { type: "button", class: "btn btn-ghost btn-sm sam-pill-cancel" });
  const pill = el("div", { class: "sam-pill", role: "status", hidden: true }, el("span", { class: "sam-spin", "aria-hidden": "true" }, icon("spinner")), pillText, pillCancel);
  const popoverList = el("div", { class: "sam-candidate-list", role: "radiogroup" });
  const popoverHint = el("span", { class: "sam-candidate-hint" });
  const popover = el("div", { class: "sam-candidates", hidden: true }, popoverList, popoverHint);
  (host.frame ?? surface).append(pill, popover);

  modes.addEventListener("click", (event) => {
    const button = event.target.closest(".sam-mode");
    if (button) {
      mode = button.dataset.mode;
      writeSetting(MODE_KEY, mode);
      paintOptions();
      letGo(event, button);
    }
  });
  keeps.addEventListener("click", (event) => {
    const button = event.target.closest(".sam-keep-btn");
    if (button) {
      keep = button.dataset.keep;
      writeSetting(KEEP_KEY, keep);
      paintOptions();
      letGo(event, button);
    }
  });
  enginePicker.addEventListener("click", (event) => {
    const button = event.target.closest(".sam-engine");
    if (button && button.dataset.engine !== engine) {
      setEngine(button.dataset.engine);
      letGo(event, button);
    }
  });
  signButton.addEventListener("click", (event) => {
    negative = !negative;
    paintOptions();
    letGo(event, signButton);
  });
  acceptButton.addEventListener("click", () => accept());
  discardButton.addEventListener("click", () => discard());
  retryButton.addEventListener("click", () => prepare(false));
  regionButton.addEventListener("click", () => host.useRegion());
  pillCancel.addEventListener("click", () => cancelJob());
  popoverList.addEventListener("click", (event) => {
    const button = event.target.closest(".sam-candidate");
    if (button) {
      choose(Number(button.dataset.index));
    }
  });

  /**
   * Tell whether the tool takes the pointer.
   * @returns {boolean} true while it is the tool.
   */
  function active() {
    return tool === "segment" && service !== null;
  }

  /**
   * Write the picker of the network: one button per network with the licence of its weights as a chip.
   */
  function paintEngines() {
    enginePicker.hidden = engines.length < 2;
    enginePicker.setAttribute("aria-label", t("ui.sam.engine.label"));
    enginePicker.replaceChildren(
      ...engines.map((item) => {
        const chip = el("span", { class: `sam-engine-licence${item.research_only ? " is-restricted" : ""}`, text: item.licence });
        const button = el("button", { type: "button", class: "segmented-btn sam-engine", "data-engine": item.component, "aria-pressed": String(item.component === engine), title: `${t("ui.sam.engine.licence")} ${item.licence}` }, el("span", { text: t(`ui.sam.engine.${item.component}`) }), chip);
        return button;
      }),
    );
  }

  /**
   * Switch the network (the embeddings of the other one do not apply): prepare the image on screen again, the
   * points stay and are decoded by the new network when it is ready.
   * @param {string} next - the component id.
   */
  function setEngine(next) {
    engine = next;
    writeSetting(ENGINE_KEY, engine);
    window.clearTimeout(pollTimer);
    const running = job;
    job = null;
    if (running) {
      service.cancel(running.id).catch(() => undefined);
    }
    ready.clear();
    candidates = [];
    asked += 1;
    status = "idle";
    paintEngines();
    paint();
    prepare(false);
  }

  /**
   * Write the option strip.
   */
  function paintOptions() {
    options.hidden = !active();
    pointsButton.textContent = t("ui.sam.mode.points");
    boxButton.textContent = t("ui.sam.mode.box");
    pointsButton.setAttribute("aria-pressed", String(mode === "points"));
    boxButton.setAttribute("aria-pressed", String(mode === "box"));
    modes.setAttribute("aria-label", t("ui.sam.mode.label"));
    keepMask.textContent = t("ui.sam.keep.mask");
    keepPolygon.textContent = t("ui.sam.keep.polygon");
    keepMask.setAttribute("aria-pressed", String(keep === "mask"));
    keepPolygon.setAttribute("aria-pressed", String(keep === "polygon"));
    keeps.setAttribute("aria-label", t("ui.sam.keep.label"));
    signButton.hidden = !host.coarse();
    signButton.textContent = t(negative ? "ui.sam.sign.negative" : "ui.sam.sign.positive");
    signButton.setAttribute("aria-pressed", String(negative));
    signButton.title = t("ui.sam.sign.hint");
    acceptButton.textContent = t("ui.sam.accept");
    acceptButton.title = t("ui.sam.accept_hint");
    acceptButton.disabled = candidates.length === 0 || tracing;
    discardButton.textContent = t("ui.sam.discard");
    discardButton.disabled = points.length === 0 && box === null;
    const wide = candidates.length > 0 && isWide(candidates[chosen].area);
    const text = failure ?? (slow ? t("ui.sam.decoding") : wide ? t("ui.sam.wide") : "");
    strip.textContent = text;
    strip.title = text;
    strip.hidden = text === "";
    strip.classList.toggle("is-error", failure !== null);
    retryButton.hidden = status !== "failed";
    regionButton.hidden = !host.hasRegion();
    regionButton.textContent = t("ui.sam.region.use");
    regionButton.title = t("ui.sam.region.hint");
    retryButton.textContent = t("ui.retry");
  }

  /**
   * Write the pill of the encoder.
   */
  function paintPill() {
    pill.hidden = !active() || status !== "preparing";
    const text = preparingText(seconds);
    pillText.textContent = t(text.key, text.params);
    pillCancel.textContent = t("ui.sam.cancel");
    pillCancel.hidden = job === null;
  }

  /**
   * Draw the points as markers: a circle with a plus or a diamond with a minus, hollow while the image is prepared.
   */
  function paintMarkers() {
    const waiting = status !== "ready" || slow;
    markers.replaceChildren(...points.map((item, index) => {
      const marker = el("button", {
        type: "button",
        class: `sam-marker ${item.positive ? "is-positive" : "is-negative"}${waiting ? " is-waiting" : ""}`,
        "data-index": String(index),
        "aria-label": t(item.positive ? "ui.sam.marker.positive" : "ui.sam.marker.negative", { index: formatNumber(index + 1), total: formatNumber(points.length) }),
        title: t("ui.sam.marker.remove"),
      }, el("span", { class: "sam-glyph", "aria-hidden": "true", text: item.positive ? "+" : "−" }));
      marker.style.left = `${item.point[0] * 100}%`;
      marker.style.top = `${item.point[1] * 100}%`;
      marker.hidden = !active();
      return marker;
    }));
    const shown = gesture?.box ?? box;
    boxMark.hidden = !active() || !shown;
    if (shown) {
      boxMark.style.left = `${shown[0] * 100}%`;
      boxMark.style.top = `${shown[1] * 100}%`;
      boxMark.style.width = `${(shown[2] - shown[0]) * 100}%`;
      boxMark.style.height = `${(shown[3] - shown[1]) * 100}%`;
    }
  }

  /**
   * Draw the current candidate on the preview canvas: the class colour at half opacity and its edge solid.
   */
  function paintPreview() {
    const item = candidates[chosen];
    preview.hidden = !active() || !item?.bits;
    if (preview.hidden) {
      return;
    }
    const grid = layer.grid();
    preview.width = grid.width;
    preview.height = grid.height;
    const context = preview.getContext("2d");
    const [r, g, b] = channels(host.classOf(host.currentClass()?.id)?.color ?? host.currentClass()?.color ?? "#808080");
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
   * @param {HTMLCanvasElement} canvas - the thumbnail.
   * @param {Object} bits - the bits of the candidate.
   * @param {Object} around - the box that holds every candidate, on the grid.
   */
  function drawThumb(canvas, bits, around) {
    canvas.width = THUMB_PX;
    canvas.height = THUMB_PX;
    const context = canvas.getContext("2d");
    const grid = layer.grid();
    const side = Math.max(around.w, around.h, 1);
    const x = around.x + around.w / 2 - side / 2;
    const y = around.y + around.h / 2 - side / 2;
    const picture = host.picture();
    if (picture?.naturalWidth) {
      const sx = picture.naturalWidth / grid.width;
      const sy = picture.naturalHeight / grid.height;
      context.drawImage(picture, x * sx, y * sy, side * sx, side * sy, 0, 0, THUMB_PX, THUMB_PX);
    }
    const tint = document.createElement("canvas");
    tint.width = grid.width;
    tint.height = grid.height;
    const color = host.classOf(host.currentClass()?.id)?.color ?? host.currentClass()?.color ?? "#808080";
    tint.getContext("2d").drawImage(layer.tinted(bits, color), bits.x, bits.y);
    context.globalAlpha = 0.6;
    context.drawImage(tint, x, y, side, side, 0, 0, THUMB_PX, THUMB_PX);
    context.globalAlpha = 1;
  }

  /**
   * Write the popover of the candidates next to the last point (closed with fewer than two candidates).
   */
  function paintPopover() {
    popover.hidden = !active() || candidates.length < 2 || candidates.some((item) => !item.bits);
    if (popover.hidden) {
      return;
    }
    const around = candidates.map((item) => ({ x: item.bits.x, y: item.bits.y, w: item.bits.w, h: item.bits.h })).reduce((a, b) => {
      const x = Math.min(a.x, b.x);
      const y = Math.min(a.y, b.y);
      return { x, y, w: Math.max(a.x + a.w, b.x + b.w) - x, h: Math.max(a.y + a.h, b.y + b.h) - y };
    });
    popoverList.setAttribute("aria-label", t("ui.sam.candidates"));
    popoverList.replaceChildren(...candidates.map((item, index) => {
      const thumb = el("canvas", { class: "sam-thumb", "aria-hidden": "true" });
      drawThumb(thumb, item.bits, around);
      const name = t(candidateKey(index, candidates.length));
      const button = el("button", {
        type: "button",
        class: "sam-candidate",
        role: "radio",
        "aria-checked": String(index === chosen),
        "data-index": String(index),
      }, thumb, el("span", { class: "sam-candidate-name", text: `${formatNumber(index + 1)} ${name}` }));
      if (index === best) {
        button.append(el("span", { class: "sam-best", text: t("ui.sam.best") }));
      }
      return button;
    }));
    popoverHint.textContent = t("ui.sam.candidates_hint");
    placePopover();
  }

  /**
   * Put the popover beside the prompts (every point and the box), inside the canvas: right, else left, else below or above.
   */
  function placePopover() {
    const frame = host.frame;
    const rects = [...markers.children, ...(boxMark.hidden ? [] : [boxMark])].map((item) => item.getBoundingClientRect());
    if (!frame || rects.length === 0) {
      return;
    }
    const outer = frame.getBoundingClientRect();
    const mark = {
      left: Math.min(...rects.map((item) => item.left)) - outer.left,
      right: Math.max(...rects.map((item) => item.right)) - outer.left,
      top: Math.min(...rects.map((item) => item.top)) - outer.top,
      bottom: Math.max(...rects.map((item) => item.bottom)) - outer.top,
    };
    const width = popover.offsetWidth || 3 * (THUMB_PX + 16);
    const height = popover.offsetHeight || THUMB_PX + 48;
    const middle = Math.min(Math.max(8, (mark.top + mark.bottom) / 2 - height / 2), Math.max(8, outer.height - height - 8));
    let left = mark.right + 12;
    let top = middle;
    if (left + width > outer.width - 8) {
      left = mark.left - width - 12;
    }
    if (left < 8) {
      left = Math.min(Math.max(8, (mark.left + mark.right) / 2 - width / 2), Math.max(8, outer.width - width - 8));
      top = mark.bottom + 12 + height <= outer.height - 8 ? mark.bottom + 12 : Math.max(8, mark.top - height - 12);
    }
    popover.style.left = `${left}px`;
    popover.style.top = `${top}px`;
  }

  /**
   * Tell the screen whether the encoding of the next image is cached (it shows "Next image ready" near the counter).
   * It is only said for the tool on screen, and it goes when the next image changes or its encoding fails.
   */
  function paintNext() {
    const now = active() && nextId !== null && ready.has(nextId);
    if (now !== nextShown) {
      nextShown = now;
      host.nextReady(now);
    }
  }

  /**
   * Draw everything of the tool again.
   */
  function paint() {
    paintNext();
    paintMarkers();
    paintPreview();
    paintPopover();
    paintPill();
    paintOptions();
    host.paintHud();
  }

  /**
   * Choose a candidate.
   * @param {number} index - its place.
   */
  function choose(index) {
    if (index < 0 || index >= candidates.length) {
      return;
    }
    chosen = index;
    paint();
    host.say(candidateKey(index, candidates.length), {});
  }

  /**
   * Ask the server to prepare the image on screen (and the next one), and follow the encoder until it is done.
   * @param {boolean} consent - the person agreed to download the weights.
   * @returns {Promise<void>} resolves when the answer is in.
   */
  async function prepare(consent) {
    if (!active() || imageId === null) {
      return;
    }
    const target = imageId;
    if (ready.has(target)) {
      status = "ready";
      paint();
      return;
    }
    status = "preparing";
    failure = null;
    paint();
    let answer;
    try {
      answer = await service.prepare([target, ...(nextId && !ready.has(nextId) ? [nextId] : [])], consent, engine);
    } catch (error) {
      if (imageId !== target) {
        return;
      }
      if (error?.code === "weights_consent_required" && !consent && (await service.consent(error))) {
        prepare(true);
        return;
      }
      fail(error);
      return;
    }
    if (imageId !== target) {
      return;
    }
    seconds = answer.encode_seconds ?? null;
    for (const [id, done] of Object.entries(answer.ready ?? {})) {
      if (done) {
        ready.add(id);
      }
    }
    job = answer.job ?? null;
    if (ready.has(target)) {
      status = "ready";
      job = null;
      paint();
      decode();
      return;
    }
    paint();
    follow(target);
  }

  /**
   * Ask about the encoder job again after a moment.
   * @param {string} target - the image it prepares.
   */
  function follow(target) {
    window.clearTimeout(pollTimer);
    pollTimer = window.setTimeout(async () => {
      if (imageId !== target || job === null || !active()) {
        return;
      }
      let now;
      try {
        now = await service.job(job.id);
      } catch (error) {
        fail(error);
        return;
      }
      if (imageId !== target) {
        return;
      }
      if (!ENDED.has(now.state)) {
        follow(target);
        return;
      }
      job = null;
      if (now.state === "done") {
        prepare(false);  // the cache answers: ready, or one more job when the next image was not in this one
        return;
      }
      status = now.state === "cancelled" ? "idle" : "failed";
      failure = now.state === "cancelled" ? null : t("ui.sam.failed");
      paint();
    }, POLL_MS);
  }

  /**
   * Show that the image could not be prepared or decoded.
   * @param {Object} error - the refusal of the API.
   */
  function fail(error) {
    status = "failed";
    job = null;
    failure = error?.code ? `${t("ui.sam.failed")} ${errorText(error)}` : t("ui.sam.failed");
    paint();
  }

  /**
   * Stop the encoder of the image on screen (Cancel of the pill); the points stay.
   */
  async function cancelJob() {
    const running = job;
    job = null;
    window.clearTimeout(pollTimer);
    status = "idle";
    paint();
    if (running) {
      await service.cancel(running.id).catch(() => undefined);
    }
  }

  /**
   * Turn the prompts into candidates (when the image is ready and there is a prompt).
   * @returns {Promise<void>} resolves when the answer is in.
   */
  async function decode() {
    if (status !== "ready" || (points.length === 0 && box === null)) {
      slow = false;
      candidates = [];
      paint();
      return;
    }
    const mine = (asked += 1);
    const target = imageId;
    const late = setTimeout(() => {
      if (mine === asked) {
        slow = true;
        paint();
      }
    }, SLOW_MS);
    let answer;
    try {
      answer = await service.decode(decodeBody(target, points, box, engine));
    } catch (error) {
      clearTimeout(late);
      if (mine !== asked || imageId !== target) {
        return;
      }
      slow = false;
      if (error?.code === "sam_not_prepared") {
        ready.delete(target);
        prepare(false);
        return;
      }
      failure = error?.code ? `${t("ui.sam.decode_failed")} ${errorText(error)}` : t("ui.sam.decode_failed");
      candidates = [];
      paint();
      return;
    }
    clearTimeout(late);
    const read = await Promise.all((answer.candidates ?? []).map(async (item) => ({ area: item.area, png: item.png, bits: await layer.decode(`data:image/png;base64,${item.png}`) })));
    if (mine !== asked || imageId !== target) {
      return;
    }
    slow = false;
    failure = null;
    candidates = read.filter((item) => item.bits);
    best = answer.best ?? null;
    chosen = best !== null && best < candidates.length ? best : candidates.length - 1;
    chosen = Math.max(0, chosen);
    paint();
  }

  /**
   * Keep the current candidate as a mask or a polygon of the person (the setting "Keep as"); the tool stays for the
   * next object.
   * @returns {boolean} true when it was kept, or its polygon is being traced.
   */
  function accept() {
    const item = candidates[chosen];
    const classId = host.currentClass()?.id ?? null;
    if (!item?.bits || classId === null || tracing) {
      if (classId === null && item) {
        host.say("ui.sam.no_class", {});
      }
      return false;
    }
    if (keep === "polygon") {
      keepAsPolygon(item, classId);
      return true;
    }
    const made = { id: host.newId(), kind: "mask", class_id: classId, source: "human", bits: item.bits, ...bitsExtent(item.bits) };
    const list = [...host.shapes(), made];
    const select = made.id;
    clearPrompts();
    host.commit(list, "mask", select);
    host.say("ui.sam.accepted", {});
    return true;
  }

  /**
   * Keep a candidate as polygons: the server traces its outline, the polygons are simplified with the default
   * tolerance (one per part of the mask) and added as new objects of the person. The candidate stays if it fails.
   * @param {Object} item - the candidate.
   * @param {string} classId - the class of the new polygons.
   * @returns {Promise<void>} resolves when they are kept or the failure is said.
   */
  async function keepAsPolygon(item, classId) {
    const target = imageId;
    const mine = asked;
    tracing = true;
    paintOptions();
    let answer;
    try {
      answer = await service.outline({ image_id: target, png: item.png });
    } catch (error) {
      tracing = false;
      if (imageId === target) {
        failure = `${t("ui.sam.outline_failed")}${error?.code ? ` ${errorText(error)}` : ""}`;
        paint();
      }
      return;
    }
    tracing = false;
    if (imageId !== target || mine !== asked) {
      paint();
      return;
    }
    const traced = answer.polygons ?? [];
    if (traced.length === 0) {
      failure = t("ui.sam.outline_failed");
      paint();
      return;
    }
    const made = polygonsOf(traced, host.imageSize(), classId, idsFrom(host.newId(), traced.length));
    const list = [...host.shapes(), ...made];
    clearPrompts();
    host.commit(list, "polygon", made[0].id);
    host.say("ui.sam.accepted_polygon", {});
  }

  /**
   * Forget the prompts and the candidates; the next tap adds again.
   */
  function clearPrompts() {
    points = [];
    negative = false;
    box = null;
    candidates = [];
    best = null;
    chosen = 0;
    gesture = null;
    asked += 1;
    slow = false;
    if (status === "ready") {
      failure = null;
    }
    paint();
  }

  /**
   * Drop the prompts (Esc).
   * @returns {boolean} true when there was something to drop.
   */
  function discard() {
    if (points.length === 0 && box === null && gesture === null) {
      return false;
    }
    clearPrompts();
    host.say("ui.sam.discarded", {});
    return true;
  }

  /**
   * Add a prompt and decode again.
   * @param {Object} change - `{point, positive}` or `{box}`.
   */
  function addPrompt(change) {
    if (change.box) {
      box = change.box;
    } else {
      points = [...points, change];
    }
    if (status === "idle" || status === "failed") {
      prepare(false);
    }
    paint();
    decode();
  }

  surface.addEventListener("contextmenu", (event) => {
    if (active()) {
      event.preventDefault();  // the right button adds a negative point
    }
  });

  surface.addEventListener("pointerdown", (event) => {
    if (!active() || (event.button !== 0 && event.button !== 2)) {
      return;
    }
    const marker = event.target.closest(".sam-marker");
    if (marker) {
      event.preventDefault();
      event.stopPropagation();
      points = points.filter((_, index) => index !== Number(marker.dataset.index));
      paint();
      decode();
      return;
    }
    event.preventDefault();
    event.stopPropagation();  // the canvas does not pan under a click of this tool
    surface.setPointerCapture?.(event.pointerId);
    const positive = event.button === 0 && !event.altKey && !negative;
    gesture = { id: event.pointerId, screen: [event.clientX, event.clientY], start: host.toImage(event), positive, box: null };
  });

  surface.addEventListener("pointermove", (event) => {
    if (!active() || gesture === null || gesture.id !== event.pointerId) {
      return;
    }
    if (gesture.box !== null || isDrag(gesture.screen, [event.clientX, event.clientY])) {
      gesture.box = relativeBox(gesture.start, host.toImage(event));
      paintMarkers();
    }
  });

  surface.addEventListener("pointerup", (event) => {
    if (!active() || gesture === null || gesture.id !== event.pointerId) {
      return;
    }
    const done = gesture;
    gesture = null;
    if (done.box !== null) {
      if (done.box[2] - done.box[0] > 0 && done.box[3] - done.box[1] > 0) {
        addPrompt({ box: done.box });
      } else {
        paintMarkers();
      }
      return;
    }
    if (mode === "box" && host.coarse()) {
      paintMarkers();
      return;  // on a finger in Box a tap does nothing: the box is a drag
    }
    const [x, y] = done.start;
    if (x < 0 || y < 0 || x > 1 || y > 1) {
      return;
    }
    addPrompt({ point: [x, y], positive: done.positive });
  });

  surface.addEventListener("pointercancel", () => {
    if (gesture !== null) {
      gesture = null;
      paintMarkers();
    }
  });

  if (service?.engines) {
    service
      .engines()
      .then((list) => {
        engines = list ?? [];
        if (!engines.some((item) => item.component === engine)) {
          engine = DEFAULT_ENGINE;
        }
        paintEngines();
      })
      .catch(() => undefined);
  }

  return {
    options,
    active,
    /**
     * Tell whether the tool holds prompts (a digit then changes the class of the next mask, not a shape).
     * @returns {boolean} true with a prompt.
     */
    busy: () => active() && (points.length > 0 || box !== null),
    /**
     * Tell whether a mask waits to be kept (Enter then keeps it).
     * @returns {boolean} true with a candidate.
     */
    hasCandidates: () => active() && candidates.length > 0,
    /**
     * Give the tool.
     * @param {string} next - the tool of the editor.
     */
    setTool(next) {
      const was = active();
      tool = next;
      if (was && !active()) {
        gesture = null;
      }
      if (active() && status !== "ready" && status !== "preparing") {
        prepare(false);
      }
      paint();
    },
    /**
     * Give the image on screen and the next one; the prompts of the last image go.
     * @param {string|null} id - the image.
     * @param {string|null} next - the next image of the queue, or null.
     */
    setImage(id, next) {
      if (id === imageId && next === nextId) {
        return;
      }
      imageId = id;
      nextId = next;
      job = null;
      window.clearTimeout(pollTimer);
      status = id !== null && ready.has(id) ? "ready" : "idle";
      failure = null;
      clearPrompts();
      if (active()) {
        prepare(false);
      }
    },
    /**
     * Give the sentence of the HUD while the tool is active.
     * @returns {{key: string, params: Object, count: string}} what the keys do and how many prompts there are.
     */
    hud() {
      const count = points.length + (box ? 1 : 0);
      return {
        key: candidates.length > 0 ? "ui.sam.hud.candidates" : "ui.sam.hud.start",
        params: { name: host.currentClass()?.name ?? "" },
        count: count > 0 ? t("ui.sam.prompts", { count }) : host.coarse() ? "" : t("ui.sam.hud.alt"),
      };
    },
    accept,
    discard,
    /**
     * Remove the last prompt (Backspace): the last point, or the box when there is no point.
     * @returns {boolean} true when one was removed.
     */
    removeLast() {
      if (points.length > 0) {
        points = points.slice(0, -1);
      } else if (box !== null) {
        box = null;
      } else {
        return false;
      }
      paint();
      decode();
      return true;
    },
    /**
     * Move to the previous or next candidate (`,` and `.`).
     * @param {number} step - -1 or 1.
     * @returns {boolean} true when there were candidates to walk.
     */
    walk(step) {
      if (candidates.length < 2) {
        return false;
      }
      choose(stepCandidate(chosen, step, candidates.length));
      return true;
    },
    /**
     * Stop a box being drawn, then drop the prompts (Esc).
     * @returns {boolean} true when there was something to stop.
     */
    escape() {
      if (!active()) {
        return false;
      }
      return discard();
    },
    cancel() {
      gesture = null;
      clearPrompts();
    },
    refresh: () => {
      paintEngines();
      paint();
    },
    /**
     * Stop following the encoder and ask the server to stop the warm worker (the view closes).
     */
    close() {
      window.clearTimeout(pollTimer);
      if (service !== null) {
        service.close();
      }
    },
  };
}
