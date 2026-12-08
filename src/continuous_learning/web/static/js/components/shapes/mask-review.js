/**
 * Review of the masks and regions a segmentation model suggested on the Label screen (docs/UX.md 4.1, issue #766).
 *
 * It has the same face as the review of suggested boxes (`box-review.js`), so the screen drives both the same way. A
 * suggestion is a guess, never a label: its pixels are drawn in the `suggestions` layer as a translucent fill in the
 * colour of its class, inside a dashed outline (long dash Likely, short dash Uncertain) with a neutral tag that names
 * the class and the level in words. Only an answer of the person turns it into a label: Accept (A or Enter), Reject
 * (X) or Correct (E, then a digit for another class, then Accept: `corrected`). Tab walks the suggestions, Uncertain
 * first. A region is one unit: accepting it makes one mask per connected part. The answers are drawn at once and sent
 * one at a time per image; a failure puts the suggestion back with a Retry, a newer version (409
 * `suggestion_changed`) or another tab (409 `label_conflict`) reads the image again. One toast per answer offers Undo,
 * and Ctrl+Z takes the last answer of the image back with the route of the server.
 *
 * In Correct the person can also paint and erase the pixels of the suggestion (`mask-fix.js`): the answer then carries
 * the edited pixels as a PNG of the size of the image and the object is saved as `corrected`; Esc gives the pixels back
 * as the model made them, and Ctrl+Z takes the strokes back one by one before the answer.
 *
 * The slider and the level toggles only filter, and only when the version gives real scores (`provides_scores`):
 * a filtered suggestion is not drawn, not walked and not answered by the keys, but it stays in the label file.
 * "Accept Likely in this image" answers the Likely suggestions that are shown, as `accepted_batch`, in one request and
 * one undo.
 * @module components/shapes/mask-review
 */

import { ApiError, api, canRetry, errorText } from "../../shell/api.js";
import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { showToast } from "../../shell/toast.js";
import { typePath } from "../../shell/types.js";
import { boxesUnder, clickTarget, drawOrder, pressTarget } from "../box-pick.js";
import { keepChipsInside } from "../chip-fit.js";
import { channels } from "./mask-layer.js";
import { createSuggestions } from "../label-suggestion.js";
import { createMaskFix } from "./mask-fix.js";
import { anySet, onlyCrumb, rescaleSet, rgbaOfSet } from "./mask-fix-pixels.js";
import { levelText, suggestionChip } from "../provenance-chip.js";

const DENSE_FROM = 3;  // from this many suggestions only the selected or hovered one shows its tag; the others a small tick
const UNDO_TOAST_MS = 5000;
const FILL_PX = 1024;  // the longest side of the picture of a suggestion on screen
const FILL_ALPHA = 0.32;
const FILL_ALPHA_SELECTED = 0.55;
const LEVELS = ["likely", "uncertain"];
/** The word for each kind of suggestion (a mask is one object; a region is the pixels of a class). */
export const KIND_WORDS = { mask: "ui.maskreview.kind.mask", region: "ui.maskreview.kind.region" };

/**
 * Create the review of suggested masks and regions.
 * @param {Object} options - how it works.
 * @param {HTMLElement} options.host - the `suggestions` layer of the canvas.
 * @param {string} options.projectId - the project.
 * @param {string} options.type - the annotation type (of polygons and masks).
 * @param {Object} options.session - the session of the label (its state, flush and adopt).
 * @param {Function} options.classOf - gives the class of an id.
 * @param {Function} options.imageId - gives the id of the image on screen.
 * @param {Function} options.onChange - called after every drawing.
 * @param {Function} options.onSaved - called with the image and the state the server keeps after an answer.
 * @param {Function} options.onChanged - called with the new model number when a newer version replaced the suggestions.
 * @param {Function} options.announce - says a sentence through the live region.
 * @param {Set<string>} [options.levels] - the levels shown at the start (both by default).
 * @param {Function} [options.onPick] - called when a click selects a suggestion.
 * @param {Function} [options.onHover] - called with the suggestion under the pointer.
 * @returns {Object} the review, with the same methods as `createBoxReview`.
 */
export function createMaskReview({ host, projectId, type, session, classOf, imageId, onChange, onSaved, onChanged, announce, levels: shownAtStart = LEVELS, onPick = () => {}, onHover = () => {} }) {
  const base = typePath(projectId, type);
  const reader = createSuggestions({ projectId, type });
  const surface = el("div", { class: "sg-surface" });
  host.append(surface);
  /** The images kept to measure whose suggestions the person asked to see (the others stay blind). */
  const revealed = new Set();
  /** The suggestions of the image on screen, in review order, with `pending` while an answer is on its way. */
  let items = [];
  let found = null;
  let selectedId = null;
  let editing = false;
  let size = { width: 1, height: 1 };
  /** The class the person chose for a suggestion before answering it: id -> class id. */
  const edits = new Map();
  const undoable = new Set();
  const chains = new Map();
  /** The score under which a suggestion is hidden by the slider (0 shows every one); only with real scores. */
  let threshold = 0;
  let levels = new Set(shownAtStart);
  let hiddenIds = new Set();
  let isolatedClass = null;
  let hoverId = null;

  const scored = () => found?.provides_scores === true;
  const shown = (item) => !scored() || (Number(item.score ?? 0) >= threshold && levels.has(item.level));
  const waiting = () => items.filter((item) => !item.pending && shown(item));
  const visible = (item) => shown(item) && !hiddenIds.has(item.id);
  const reachable = () => waiting().filter(visible);
  const classIdOf = (item) => edits.get(item.id) ?? item.class_id;
  /** The brush of Correct: it paints the pixels of the selected suggestion while the person corrects it. */
  const fix = createMaskFix({
    target: () => (editing ? items.find((item) => item.id === selectedId && !item.pending && item.set) ?? null : null),
    image: () => size,
    onEdit: (item, done) => {
      if (!edits.has(item.id)) {
        edits.set(item.id, classIdOf(item));
      }
      item.fillKey = null;
      if (done) {
        render();
      } else {
        fillOf(item);
      }
    },
    onTool: () => render(),
  });

  /**
   * Say what a suggested mask or region is, for a screen reader and the tooltip.
   * @param {Object} item - the suggestion.
   * @returns {string} for example "Suggestion, Snow, Uncertain, region 2 of 4. Not a label yet."
   */
  function describe(item) {
    const named = classOf(classIdOf(item));
    return t("ui.maskreview.describe", {
      name: named ? named.name : classIdOf(item),
      level: levelText(item.level),
      kind: t(KIND_WORDS[item.kind]),
      index: formatNumber(Math.max(1, waiting().indexOf(item) + 1)),
      total: formatNumber(waiting().length),
    });
  }

  /**
   * Address of the PNG of a suggestion.
   * @param {string} id - the image.
   * @param {Object} item - the suggestion.
   * @returns {string} the route.
   */
  function pixelsUrl(id, item) {
    return `${base}/suggestions/${encodeURIComponent(id)}/masks/${encodeURIComponent(item.id)}.png${revealed.has(id) ? "?include_reference=true" : ""}`;
  }

  /**
   * Read the PNG of a suggestion into a canvas that holds its colour where it is set (smaller than the image when the
   * image is large) and draw again when it is ready.
   * @param {string} id - the image.
   * @param {Object} item - the suggestion.
   */
  async function loadFill(id, item) {
    const picture = new Image();
    picture.decoding = "async";
    picture.src = pixelsUrl(id, item);
    try {
      await picture.decode();
    } catch {
      return;
    }
    if (imageId() !== id || !items.includes(item)) {
      return;
    }
    const scale = Math.min(1, FILL_PX / Math.max(picture.naturalWidth, picture.naturalHeight));
    const width = Math.max(1, Math.round(picture.naturalWidth * scale));
    const height = Math.max(1, Math.round(picture.naturalHeight * scale));
    const work = document.createElement("canvas");
    work.width = width;
    work.height = height;
    const context = work.getContext("2d", { willReadFrequently: true });
    context.drawImage(picture, 0, 0, width, height);
    item.set = new Uint8Array(width * height);
    item.setSize = { width, height };
    const data = context.getImageData(0, 0, width, height);
    for (let index = 0; index < item.set.length; index += 1) {
      item.set[index] = data.data[index * 4] > 127 ? 1 : 0;
    }
    item.picture = data;
    render();
  }

  /**
   * Paint the fill of a suggestion in the colour of its class.
   * @param {Object} item - the suggestion, with its pixels read.
   * @returns {HTMLCanvasElement|null} the canvas, or null while the pixels are not read.
   */
  function fillOf(item) {
    if (!item.picture) {
      return null;
    }
    const color = classOf(classIdOf(item))?.color ?? null;
    const key = `${color}|${item.id === selectedId}`;
    if (item.fillKey !== key) {
      const [red, green, blue] = channels(color ?? "#7f7f7f");
      const canvas = item.fill ?? el("canvas", { class: "sg-fill", "aria-hidden": "true" });
      canvas.width = item.setSize.width;
      canvas.height = item.setSize.height;
      const context = canvas.getContext("2d");
      const out = context.createImageData(canvas.width, canvas.height);
      for (let index = 0; index < item.set.length; index += 1) {
        if (item.set[index]) {
          out.data.set([red, green, blue, 255], index * 4);
        }
      }
      context.putImageData(out, 0, 0);
      canvas.style.opacity = String(item.id === selectedId ? FILL_ALPHA_SELECTED : FILL_ALPHA);
      item.fill = canvas;
      item.fillKey = key;
    }
    return item.fill;
  }

  /**
   * Place an element over a relative box.
   * @param {HTMLElement} node - the element.
   * @param {number[]} bbox - `[x, y, w, h]`.
   */
  function place(node, [x, y, w, h]) {
    node.style.left = `${x * 100}%`;
    node.style.top = `${y * 100}%`;
    node.style.width = `${w * 100}%`;
    node.style.height = `${h * 100}%`;
  }

  /**
   * Build the dashed outline of a box: a white line, a black line and the dashed line of the level between them.
   * @returns {SVGElement} the outline.
   */
  function outline() {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");
    svg.setAttribute("class", "sg-line");
    svg.setAttribute("aria-hidden", "true");
    for (const part of ["white", "black", "dash"]) {
      const rect = document.createElementNS(ns, "rect");
      rect.setAttribute("class", `sg-${part}`);
      rect.setAttribute("width", "100%");
      rect.setAttribute("height", "100%");
      svg.append(rect);
    }
    return svg;
  }

  /**
   * Build the outline element of one suggestion (the fill is drawn apart, under every outline).
   * @param {Object} item - the suggestion.
   * @returns {HTMLElement} the outline with its tag.
   */
  function node(item) {
    const named = classOf(classIdOf(item));
    const box = el(
      "div",
      {
        class: `sg-box sg-mask is-${item.level}${item.id === selectedId ? " is-selected" : ""}${item.pending ? " is-pending" : ""}${edits.has(item.id) ? " is-edited" : ""}${item.id === hoverId ? " is-hovered" : ""}${isolatedClass !== null && classIdOf(item) !== isolatedClass ? " is-apart" : ""}`,
        "data-sg": item.id,
        role: "img",
        "aria-label": describe(item),
        title: describe(item),
      },
      outline(),
      el("span", { class: "sg-tag" }, suggestionChip(named ?? null, item.level)),
      el("span", { class: "sg-tick", style: `--c: ${named?.color ?? "var(--suggest-on-canvas)"}`, "aria-hidden": "true" }),
    );
    place(box, item.bbox);
    return box;
  }

  /**
   * Draw every suggestion again and tell the screen.
   */
  function render() {
    const drawn = drawOrder(items.filter(visible).map((item) => ({ id: item.id, bbox: item.bbox, item })));
    surface.classList.toggle("is-dense", drawn.length >= DENSE_FROM);
    const fills = drawn.map((entry) => fillOf(entry.item)).filter(Boolean);
    const paintable = editing && items.some((item) => item.id === selectedId && !item.pending && item.set);
    surface.replaceChildren(...fills, ...drawn.map((entry) => node(entry.item)), ...(paintable ? [fix.element] : []));
    keepChipsInside(surface, ".sg-tag");
    onChange();
  }

  /**
   * Mark the hovered suggestion on the image without drawing the rest again.
   */
  function paintHover() {
    for (const box of surface.querySelectorAll("[data-sg]")) {
      box.classList.toggle("is-hovered", box.dataset.sg === hoverId);
    }
  }

  /**
   * Make a suggestion the selected one.
   * @param {string|null} id - its id, or null.
   * @param {boolean} [say=false] - true to say it through the live strip (walking with the keyboard).
   */
  function select(id, say = false) {
    editing = id !== null && edits.has(id);
    selectedId = id;
    hoverId = null;
    render();
    const item = items.find((entry) => entry.id === id);
    if (say && item) {
      announce(describe(item));
    }
  }

  /**
   * Give the suggestion the next answer should go to after `id` leaves: the one after it, else the one before.
   * @param {string} id - the suggestion answered.
   * @returns {string|null} its id, or null when none is left.
   */
  function following(id) {
    const rest = reachable();
    const at = rest.findIndex((item) => item.id === id);
    const next = rest[at + 1] ?? rest[at - 1] ?? null;
    return next && next.id !== id ? next.id : null;
  }

  /**
   * Read the suggestions of an image again (after a conflict, an undo or a newer version) and show them.
   * @param {string} id - the image.
   * @returns {Promise<void>} resolves when they are shown.
   */
  async function refresh(id) {
    reader.forget(id);
    try {
      const out = await api(`${base}/labels/${id}`, { quiet: true });
      onSaved(id, session.adopt(id, out));
    } catch (error) {
      /* the screen keeps the state it has */
    }
    await open(id);
  }

  /**
   * Take the suggestions of the image into the layer.
   * @param {string} id - the image.
   * @param {Object|null} reading - the answer of the API, or null.
   */
  function show(id, reading) {
    if (imageId() !== id) {
      return;
    }
    found = reading && reading.has_suggestion ? reading : null;
    items = found ? found.masks.map((mask) => ({ ...mask, pending: false })) : [];
    edits.clear();
    hiddenIds = new Set([...hiddenIds].filter((hidden) => items.some((item) => item.id === hidden)));
    editing = false;
    selectedId = reachable()[0]?.id ?? null;
    render();
    for (const item of items) {
      loadFill(id, item);
    }
    if (selectedId !== null) {
      announce(describe(reachable()[0]));
    }
  }

  /**
   * Read and draw the suggestions of an image.
   * @param {string} id - the image.
   * @returns {Promise<void>} resolves when they are drawn.
   */
  async function open(id) {
    const reading = await reader.load(id, revealed.has(id));
    show(id, reading);
  }

  /**
   * Write the pixels of a suggestion as a PNG of the size of the image, in base64 (white where set).
   * @param {Object} item - the suggestion, with its pixels read.
   * @returns {string} the PNG without the `data:` prefix.
   */
  function pngOf(item) {
    const full = size.width > 1 ? size : item.setSize;
    const canvas = document.createElement("canvas");
    canvas.width = full.width;
    canvas.height = full.height;
    const pixels = rgbaOfSet(rescaleSet(item.set, item.setSize, full));
    canvas.getContext("2d").putImageData(new ImageData(pixels, full.width, full.height), 0, 0);
    return canvas.toDataURL("image/png").split(",")[1];
  }

  /**
   * Build the answer of the server for one suggestion from what the person did to it.
   * @param {Object} item - the suggestion.
   * @param {boolean} reject - true for Reject.
   * @returns {Object} `{id, action, class_id?, png?}`.
   */
  function operation(item, reject) {
    if (reject) {
      return { id: item.id, action: "reject" };
    }
    const changedClass = edits.has(item.id) && edits.get(item.id) !== item.class_id;
    const painted = item.set && fix.touched(item);
    if (painted) {
      return { id: item.id, action: "correct", png: pngOf(item), ...(changedClass ? { class_id: edits.get(item.id) } : {}) };
    }
    return changedClass ? { id: item.id, action: "correct", class_id: edits.get(item.id) } : { id: item.id, action: "accept" };
  }

  /**
   * Write the toast of an answer, with Undo.
   * @param {string} id - the image.
   * @param {Object} op - the answer sent.
   * @param {string} named - the name of the class.
   */
  function say(id, op, named) {
    const key = op.action === "reject" ? "ui.maskreview.rejected" : op.action === "correct" ? "ui.maskreview.corrected" : "ui.maskreview.accepted";
    showToast(t(key, { name: named }), { kind: "ok", plain: true, group: "review-answer", actionLabel: t("ui.label.undo"), onAction: () => undo(id), timeout: UNDO_TOAST_MS });
  }

  /**
   * Tell whether an error says another version or another tab changed the image, and read it again.
   * @param {string} id - the image.
   * @param {Error} error - what failed.
   * @returns {Promise<boolean>} true when the image was read again.
   */
  async function stale(id, error) {
    if (!(error instanceof ApiError && (error.code === "suggestion_changed" || error.code === "label_conflict"))) {
      return false;
    }
    showToast(t(error.code === "suggestion_changed" ? "ui.maskreview.changed" : "ui.maskreview.conflict"), { kind: "warn" });
    if (error.code === "suggestion_changed") {
      onChanged(error.params?.model ?? null);
    }
    await refresh(id);
    return true;
  }

  /**
   * Send answers (after the changes of the image waiting to be saved) and take the result.
   * @param {string} id - the image.
   * @param {Object[]} group - the suggestions answered.
   * @param {Object[]} ops - the answers, one per suggestion.
   * @param {string|null} run - the run of the suggestions the person saw.
   * @param {boolean} batch - true for "Accept Likely in this image".
   * @returns {Promise<void>} resolves when the answer is saved or was put back.
   */
  async function send(id, group, ops, run, batch) {
    try {
      await session.flush();
      const state = session.state(id) ?? (await session.load(id));
      const out = await api(`${base}/suggestions/${id}/review`, { method: "POST", body: { rev: state.rev, run, ops, ...(batch ? { batch: true } : {}) }, quiet: true });
      undoable.add(id);
      reader.forget(id);
      onSaved(id, session.adopt(id, out));
      if (imageId() === id) {
        const gone = new Set(group.map((item) => item.id));
        items = items.filter((entry) => !gone.has(entry.id));
        for (const item of group) {
          edits.delete(item.id);
        }
        render();
      }
      if (batch) {
        showToast(t("ui.maskreview.accepted_all.done", { count: group.length }), { kind: "ok", plain: true, group: "review-answer", actionLabel: t("ui.label.undo"), onAction: () => undo(id), timeout: UNDO_TOAST_MS });
      } else {
        say(id, ops[0], classOf(ops[0].class_id ?? group[0].class_id)?.name ?? group[0].class_id);
      }
    } catch (error) {
      if (await stale(id, error)) {
        return;
      }
      for (const item of group) {
        item.pending = false;
      }
      if (imageId() === id) {
        selectedId = group[0].id;
        render();
      }
      const again = canRetry(error) ? { actionLabel: t("ui.retry"), onAction: () => { for (const item of group) { item.pending = true; } render(); send(id, group, ops, run, batch); } } : {};
      showToast(`${t("ui.review.not_saved")} ${errorText(error)}`, { kind: "error", plain: true, timeout: 0, ...again });
    }
  }

  /**
   * Answer the selected suggestion: Accept (with the class the person chose, so a changed class is `corrected`) or Reject.
   * @param {boolean} reject - true for Reject.
   * @returns {boolean} true when there was a suggestion to answer.
   */
  function answer(reject) {
    const item = items.find((entry) => entry.id === selectedId);
    const id = imageId();
    if (!item || item.pending || id === null) {
      return false;
    }
    if (!reject && item.set && fix.touched(item) && (!anySet(item.set) || onlyCrumb(item.set, item.original))) {
      showToast(t(anySet(item.set) ? "ui.maskreview.fix.crumb" : "ui.maskreview.fix.empty"), { kind: "warn" });
      return false;
    }
    const op = operation(item, reject);
    item.pending = true;
    const next = following(item.id);
    selectedId = next;
    editing = next !== null && edits.has(next);
    render();
    const nextItem = items.find((entry) => entry.id === next);
    const named = classOf(op.class_id ?? item.class_id)?.name ?? item.class_id;
    const done = t(reject ? "ui.maskreview.rejected" : "ui.maskreview.accepted", { name: named });
    announce(nextItem ? t("ui.maskreview.next", { done, name: classOf(classIdOf(nextItem))?.name ?? "", level: levelText(nextItem.level) }) : done);
    const run = found?.run ?? item.run ?? null;
    chains.set(id, (chains.get(id) ?? Promise.resolve()).then(() => send(id, [item], [op], run, false)));
    return true;
  }

  /**
   * Give the suggestions "Accept Likely in this image" answers: the Likely ones that are shown and not on their way.
   * @returns {Object[]} the suggestions.
   */
  function acceptable() {
    return waiting().filter((item) => item.level === "likely");
  }

  /**
   * Accept every Likely suggestion that is shown, as they are, in one request (`accepted_batch`), with one Undo.
   * @returns {number} how many suggestions were sent (0 when there is none to accept).
   */
  function acceptAll() {
    const id = imageId();
    const group = acceptable();
    if (id === null || group.length === 0) {
      return 0;
    }
    for (const item of group) {
      item.pending = true;
      edits.delete(item.id);
    }
    editing = false;
    selectedId = reachable()[0]?.id ?? null;
    render();
    const run = found?.run ?? group[0].run ?? null;
    const ops = group.map((item) => ({ id: item.id, action: "accept" }));
    chains.set(id, (chains.get(id) ?? Promise.resolve()).then(() => send(id, group, ops, run, true)));
    announce(t("ui.maskreview.accepted_all", { count: group.length }));
    return group.length;
  }

  /**
   * Take back the last answer of an image (the server's undo of a review) and show its suggestion again.
   * @param {string} id - the image.
   * @returns {Promise<void>} resolves when the image is drawn again.
   */
  async function undo(id) {
    if (!undoable.has(id)) {
      showToast(t("ui.label.undo.nothing"));
      return;
    }
    undoable.delete(id);  // at once: a second press while this one is on its way has nothing left to take back (it would send a revision that is already old)
    await (chains.get(id) ?? Promise.resolve());
    try {
      await session.flush();
      const state = session.state(id) ?? (await session.load(id));
      const out = await api(`${base}/suggestions/${id}/undo`, { method: "POST", body: { rev: state.rev }, quiet: true });
      onSaved(id, session.adopt(id, out));
      announce(t("ui.label.undo.done"));
      reader.forget(id);
      await open(id);
    } catch (error) {
      undoable.add(id);
      showToast(t("ui.label.undo.failed", { reason: errorText(error) }), { kind: "error" });
      await refresh(id);
    }
  }

  /**
   * Convert a pointer position into relative image coordinates.
   * @param {PointerEvent} event - the event.
   * @returns {{x: number, y: number}} the point.
   */
  function toImage(event) {
    const rect = surface.getBoundingClientRect();
    return { x: (event.clientX - rect.left) / rect.width, y: (event.clientY - rect.top) / rect.height };
  }

  /**
   * Give the suggestions whose pixels hold a point, the smallest first.
   * @param {{x: number, y: number}} point - the point, relative to the image.
   * @returns {string[]} their ids.
   */
  function under(point) {
    const inside = boxesUnder(reachable().map((item) => ({ id: item.id, bbox: item.bbox })), point);
    return inside.filter((id) => {
      const item = items.find((entry) => entry.id === id);
      if (!item?.set) {
        return true;  // the pixels are still being read: the box decides
      }
      const column = Math.min(item.setSize.width - 1, Math.floor(point.x * item.setSize.width));
      const row = Math.min(item.setSize.height - 1, Math.floor(point.y * item.setSize.height));
      return item.set[row * item.setSize.width + column] === 1;
    }).sort((first, second) => (items.find((entry) => entry.id === first)?.area ?? 0) - (items.find((entry) => entry.id === second)?.area ?? 0));
  }

  surface.addEventListener("pointerdown", (event) => {
    const target = event.target instanceof Element ? event.target : null;
    if (event.button !== 0 || !target?.closest("[data-sg]") || (event.pointerType === "touch" && !event.isPrimary)) {
      return;
    }
    const held = under(toImage(event));
    const id = pressTarget(held, selectedId);
    const item = items.find((entry) => entry.id === id);
    if (!item || item.pending) {
      return;
    }
    event.stopPropagation();  // the canvas does not pan under a suggestion
    const next = id === selectedId ? clickTarget(held, selectedId) ?? id : id;
    select(next, true);
    onPick(next);
  });
  surface.addEventListener("dblclick", (event) => event.stopPropagation());
  surface.addEventListener("pointermove", (event) => {
    if (event.pointerType === "touch") {
      return;
    }
    const over = event.target instanceof Element && event.target.closest("[data-sg]");
    const id = over ? pressTarget(under(toImage(event)), selectedId) : null;
    if (id !== hoverId) {
      hoverId = id;
      paintHover();
      onHover(id);
    }
  });
  surface.addEventListener("pointerleave", () => {
    if (hoverId !== null) {
      hoverId = null;
      paintHover();
      onHover(null);
    }
  });

  /**
   * Pick the suggestion a click took and tell the screen (shared by `hasAt` and `pickAt`).
   * @param {{x: number, y: number}} point - the point, relative to the image.
   * @returns {string[]} the ids under it.
   */
  function heldAt(point) {
    return under(point);
  }

  return {
    open,
    hasAt: (point) => heldAt(point).length > 0,
    pickAt(point) {
      const next = clickTarget(heldAt(point), selectedId);
      if (next === null) {
        return;
      }
      if (next !== selectedId) {
        select(next, true);
      }
      onPick(next);
    },
    forgetAll() {
      reader.clear();
    },
    reveal(id) {
      revealed.add(id);
      return open(id);
    },
    revealed: (id) => revealed.has(id),
    prefetch(id) {
      reader.load(id);
    },
    clear() {
      found = null;
      items = [];
      edits.clear();
      editing = false;
      selectedId = null;
      render();
    },
    setImage(width, height) {
      size = { width, height };
    },
    setZoom(zoom) {
      host.style.setProperty("--zoom", String(zoom));
      keepChipsInside(surface, ".sg-tag");
    },
    setPeek(on) {
      host.classList.toggle("is-peek", on);
    },
    /**
     * Hide the suggestions whose score is under a threshold (the slider); only with real scores.
     * @param {number} value - the score from which a suggestion is shown (0 shows all).
     */
    setThreshold(value) {
      threshold = value;
      if (!reachable().some((entry) => entry.id === selectedId)) {
        editing = false;
        selectedId = reachable()[0]?.id ?? null;
      }
      render();
    },
    /**
     * Show only the suggestions of some levels (the toggles of the bar); only with real scores.
     * @param {Set<string>} next - the levels to show.
     */
    setLevels(next) {
      levels = new Set(next);
      if (!reachable().some((entry) => entry.id === selectedId)) {
        editing = false;
        selectedId = reachable()[0]?.id ?? null;
      }
      render();
    },
    /**
     * Tell whether the version that suggested gives real scores (the slider and the levels make sense).
     * @returns {boolean} true when it does; false for hard masks, where every suggestion is Uncertain.
     */
    scored,
    /**
     * Give the scores of the suggestions of the image on screen, from the lowest, for the steps of the slider.
     * @returns {number[]} the scores.
     */
    scores: () => items.filter((item) => !item.pending).map((item) => Number(item.score ?? 0)).sort((first, second) => first - second),
    tally() {
      const open = items.filter((entry) => !entry.pending);
      return { shown: open.filter(shown).length, total: open.length };
    },
    acceptable: () => acceptable().length,
    acceptAll,
    count: () => waiting().length,
    selected: () => items.find((entry) => entry.id === selectedId && !entry.pending) ?? null,
    index: () => waiting().findIndex((entry) => entry.id === selectedId),
    look(item) {
      const named = classOf(classIdOf(item));
      return { name: named?.name ?? classIdOf(item), color: named?.color ?? null, level: item.level, text: describe(item), classId: classIdOf(item) };
    },
    active: () => items.some((entry) => entry.id === selectedId && !entry.pending),
    editing: () => editing,
    setEditing(on) {
      if (on && !this.active()) {
        return;
      }
      if (!on) {
        const item = items.find((entry) => entry.id === selectedId);
        if (item) {
          fix.restore(item);
        }
        edits.delete(selectedId);
        fix.hideRing();
      }
      editing = on;
      render();
    },
    /**
     * Give the brush of Correct to the strip: its tool, its size and the steps back.
     * @returns {Object} `tool`, `setTool`, `size`, `setSize`, `resize`, `undoStroke`, `restore`, `touched` and `reduced`.
     */
    brush: () => ({
      tool: fix.tool,
      setTool: fix.setTool,
      size: fix.size,
      setSize: fix.setSize,
      resize: fix.resize,
      undoStroke: () => {
        const item = items.find((entry) => entry.id === selectedId && !entry.pending);
        return Boolean(editing && item?.set && fix.undo(item));
      },
      restore: () => {
        const item = items.find((entry) => entry.id === selectedId && !entry.pending);
        if (item?.set && fix.restore(item)) {
          announce(t("ui.maskreview.fix.restored"));
        }
      },
      touched: () => {
        const item = items.find((entry) => entry.id === selectedId && !entry.pending);
        return Boolean(item?.set && fix.touched(item));
      },
      reduced: () => fix.reduced(items.find((entry) => entry.id === selectedId && !entry.pending) ?? null),
    }),
    walk(step) {
      const rest = reachable();
      if (rest.length === 0) {
        return false;
      }
      const at = rest.findIndex((entry) => entry.id === selectedId);
      select(rest[(at + step + rest.length) % rest.length].id, true);
      return true;
    },
    select,
    accept: () => answer(false),
    reject: () => answer(true),
    rejectOne(id) {
      if (!items.some((entry) => entry.id === id && !entry.pending)) {
        return false;
      }
      selectedId = id;
      return answer(true);
    },
    list() {
      return waiting().map((item) => ({ id: item.id, class_id: classIdOf(item), bbox: [...item.bbox], level: item.level, kind: item.kind, edited: edits.has(item.id) }));
    },
    /**
     * Select the first suggested region that is shown and accept it as it is (click-to-segment offers this).
     * @returns {boolean} true when a region was answered.
     */
    acceptRegion() {
      const region = reachable().find((item) => item.kind === "region");
      if (!region) {
        return false;
      }
      selectedId = region.id;
      return answer(false);
    },
    setHidden(ids, classId) {
      hiddenIds = new Set(ids);
      isolatedClass = classId;
      if (selectedId !== null && hiddenIds.has(selectedId)) {
        selectedId = following(selectedId);
        editing = selectedId !== null && edits.has(selectedId);
      }
      render();
    },
    setHover(id) {
      hoverId = id;
      paintHover();
    },
    describeOne(id) {
      const item = items.find((entry) => entry.id === id);
      return item ? describe(item) : "";
    },
    setClass(classId) {
      const item = this.selected();
      if (item) {
        edits.set(item.id, classId);
        editing = true;
        render();
      }
    },
    nudge() {
      /* a suggested mask has no box to move: Correct changes its class */
    },
    resizeBy() {
      /* a suggested mask has no box to resize */
    },
    undo,
    canUndo: (id) => undoable.has(id),
    forgetUndo(id) {
      undoable.delete(id);
    },
    redraw: render,
    refresh,
  };
}
