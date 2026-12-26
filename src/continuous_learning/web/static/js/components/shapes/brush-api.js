/**
 * The methods of the brush.
 * @module components/shapes/brush-api
 */

import { t } from "../../shell/i18n.js";
import { placeRing, refresh, setSize, setTool } from "./brush-ring.js";
import { begin, cancel, extend, fillHolesOfTarget, finish } from "./brush-stroke.js";
import { stepSize } from "./mask-pixels.js";

/**
 * Give the key of what the HUD says with the brush or the eraser: the tool and what it works on.
 * @param {Object} s - the state of the brush.
 * @param {Object|null} chosen - the selected shape.
 * @returns {string} the text key.
 */
function hudKey(s, chosen) {
  if (s.tool === "eraser") {
    return chosen?.kind === "polygon" ? "ui.brush.hud.eraser_polygon"
      : chosen?.kind === "mask" ? "ui.brush.hud.eraser_mask" : "ui.brush.hud.eraser";
  }
  return chosen?.kind === "mask" ? "ui.brush.hud.extend" : "ui.brush.hud.brush";
}

/**
 * Give what the HUD says with the brush or the eraser.
 * @param {Object} s - the state of the brush.
 * @param {boolean} focused - the canvas has the keyboard focus.
 * @returns {{key: string, params: Object, count: string}} the text key, its values and the counter text.
 */
function brushHud(s, focused) {
  const chosen = s.host.selected();
  const item = s.host.currentClass();
  const digit = item ? s.host.digitOf(item.id) : null;
  const key = hudKey(s, chosen);
  // a selected mask is named as in the Shapes list ("person #2"); the brush alone names the class and its key
  const place = chosen?.kind === "mask" ? s.host.shapes().findIndex((shape) => shape.id === chosen.id) + 1 : 0;
  const name = place > 0
    ? `${s.host.classOf(chosen.class_id)?.name ?? chosen.class_id} ${t("ui.boxes.shapes.number", { number: place })}`
    : item ? (digit === null ? item.name : `${item.name} (${digit})`) : "";
  const penText = focused && (s.pen || s.byKeys) ? t(s.pen ? "ui.brush.pen_down" : "ui.brush.pen_up") : "";
  const keyText = s.host.coarse() ? "" : t(s.tool === "brush" ? "ui.brush.alt_hint" : "ui.brush.eraser_hint");
  // the size is written once, next to its slider: the counter keeps the pen and the keys of the tool
  return { key, params: { name }, count: [penText, keyText].filter(Boolean).join(" · ") };
}

/**
 * Lower or lift the keyboard pen (Enter): down then up without moving is one stamp; up ends the stroke.
 * Lowering it is said, since the counter is not read out; the end of the stroke is said by what it makes.
 * @param {Object} s - the state of the brush.
 */
function penToggle(s) {
  s.byKeys = true;
  if (s.pen) {
    s.pen = false;
    finish(s);
  } else {
    s.cursor ??= [0.5, 0.5];
    s.showRing = true;
    s.pen = begin(s, s.tool === "eraser" ? "eraser" : "brush", s.cursor, { id: "keyboard", touch: false, keyboard: true });
    s.host.say("ui.brush.pen_down");
  }
  placeRing(s);
  s.host.paintHud();
}

/**
 * Move the ring with the arrows; with the pen down it paints.
 * @param {Object} s - the state of the brush.
 * @param {number} dx - pixels of the image to the right.
 * @param {number} dy - pixels of the image down.
 */
function penMove(s, dx, dy) {
  s.byKeys = true;
  const image = s.host.image();
  s.cursor ??= [0.5, 0.5];
  s.cursor = [Math.min(1, Math.max(0, s.cursor[0] + dx / image.width)), Math.min(1, Math.max(0, s.cursor[1] + dy / image.height))];
  s.showRing = true;
  if (s.pen && s.stroke !== null) {
    extend(s, s.cursor, true);
  }
  placeRing(s);
}

/**
 * Esc: lift the keyboard pen (ending its stroke), or drop a stroke being dragged.
 * @param {Object} s - the state of the brush.
 * @returns {boolean} true when there was one.
 */
function brushEscape(s) {
  if (s.pen) {
    s.pen = false;
    finish(s);
    s.host.paintHud();
    return true;
  }
  return cancel(s);
}

/**
 * The methods of the brush that the polygon editor and the screen call.
 * @param {Object} s - the state of the brush.
 * @returns {Object} the methods.
 */
export function brushApi(s) {
  return {
    options: s.options,
    setTool: (next) => setTool(s, next),
    tool: () => s.tool,
    active: () => s.tool === "brush" || s.tool === "eraser",
    painting: () => s.stroke !== null,
    /**
     * Give the id of the mask the stroke canvas shows instead of the layer (while one mask is painted).
     * @returns {string|null} the id, or null.
     */
    hidden: () => (s.stroke?.single && s.stroke.targets[0] ? s.stroke.targets[0].id : null),
    hud: (focused) => brushHud(s, focused),
    /**
     * Make the brush bigger or smaller (`[` and `]`).
     * @param {boolean} grow - true for bigger.
     * @param {boolean} big - Shift: 50 %.
     */
    resize(grow, big) {
      setSize(s, stepSize(s.size, grow, big), true);
    },
    penToggle: () => penToggle(s),
    penMove: (dx, dy) => penMove(s, dx, dy),
    penDown: () => s.pen,
    escape: () => brushEscape(s),
    cancel: () => cancel(s),
    fillHoles: () => fillHolesOfTarget(s),
    /**
     * Keep the ring at its size on screen after a zoom.
     */
    setZoom() {
      placeRing(s);
    },
    /**
     * Show or hide the ring when the canvas gets or loses the keyboard focus.
     * @param {boolean} on - the canvas has the focus.
     */
    setFocus(on) {
      if (on && s.cursor !== null) {
        s.showRing = true;
      }
      placeRing(s);
      s.host.paintHud();
    },
    refresh: () => refresh(s),
    size: () => s.size
  };
}
