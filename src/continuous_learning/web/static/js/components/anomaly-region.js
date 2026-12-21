/**
 * "Defect region" of the anomaly type: the region of the defect that came with the image (its imported mask) drawn
 * over it in the labels layer of the canvas, as a light tint with an outline around it so a thin defect stays
 * visible. It is on by default and remembered per project. The control is disabled, and says why, on an image that
 * came with no mask, and says so when the mask marks nothing (a Normal image). The region is only shown: the anomaly
 * type learns the side of a whole image, so there is nothing to draw or edit here.
 * @module components/anomaly-region
 */

import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { readSetting, writeSetting } from "../shell/store.js";

const KEY = "region_";
const PROBE = 256;  // the longer side of the copy read to tell whether a region marks anything

/**
 * Tell whether a loaded region picture marks nothing (every pixel transparent).
 * @param {HTMLImageElement} picture - the region picture, loaded.
 * @returns {boolean} true when nothing is marked.
 */
function isBlank(picture) {
  const scale = Math.min(1, PROBE / Math.max(picture.naturalWidth, picture.naturalHeight, 1));
  const canvas = document.createElement("canvas");
  canvas.width = Math.max(1, Math.round(picture.naturalWidth * scale));
  canvas.height = Math.max(1, Math.round(picture.naturalHeight * scale));
  const context = canvas.getContext("2d", { willReadFrequently: true });
  context.drawImage(picture, 0, 0, canvas.width, canvas.height);
  const { data } = context.getImageData(0, 0, canvas.width, canvas.height);
  for (let index = 3; index < data.length; index += 4) {
    if (data[index] > 0) {
      return false;
    }
  }
  return true;
}

/**
 * Tell the page the state of the control.
 * @param {Object} s - the state of the control.
 */
function report(s) {
  const empty = s.on && s.available && s.blank !== null && s.blank === s.picture.getAttribute("src");
  s.onChange({ on: s.on, available: s.available, empty });
}

/**
 * The region picture loaded: find out whether it marks anything, and say so when the person just asked for it.
 * @param {Object} s - the state of the control.
 */
function regionLoaded(s) {
  const source = s.picture.getAttribute("src");
  s.blank = s.isBlank(s.picture) ? source : null;
  if (s.asked && s.blank !== null) {
    s.onBlocked(t("ui.anomaly.region.empty"));
  }
  s.asked = false;
  report(s);
}

/**
 * Show or hide the region and tell the page.
 * @param {Object} s - the state of the control: `on`, `available`, `asked`, `blank`, `picture`, `projectId` and
 *   `onChange`.
 * @param {string|null} imageId - the image whose region to draw, or null for none.
 */
function paintRegion(s, imageId) {
  const shown = s.on && s.available && imageId !== null;
  const source = `/api/projects/${s.projectId}/images/${imageId}/defect-region.png`;
  if (shown && s.picture.getAttribute("src") !== source) {
    s.picture.src = source;  // `asked` waits for the picture to load
  } else {
    if (shown && s.asked && s.blank === source) {
      s.onBlocked(t("ui.anomaly.region.empty"));
    }
    s.asked = false;
  }
  s.picture.hidden = !shown;
  report(s);
}

/**
 * Create "Defect region" for a project.
 * @param {Object} options - how it works.
 * @param {string} options.projectId - the project (the choice is remembered for it).
 * @param {HTMLElement} options.layer - the labels layer of the canvas.
 * @param {Function} options.onChange - called with `{on, available, empty}` when the state of the control changes:
 *   `on` is whether the region is drawn, `available` whether the image on screen came with a mask, `empty` whether
 *   that mask marks nothing.
 * @param {Function} options.onBlocked - called with the text that says why there is no region, when the person asks for it
 *   and the image has no mask or its mask marks nothing.
 * @param {Function} [options.readsBlank] - tells whether a loaded region picture marks nothing (reads its pixels).
 * @returns {{isOn: Function, toggle: Function, setImage: Function}} whether the region is on,
 *   `toggle()` (when the image has no mask nothing changes and `onBlocked` gets the reason), and `setImage(image)` (the image on screen with its
 *   `id` and `masks`, or null).
 */
export function createAnomalyRegion({ projectId, layer, onChange, onBlocked, readsBlank = isBlank }) {
  const picture = el("img", { class: "anomaly-region", alt: "", "aria-hidden": "true", draggable: "false" });
  picture.hidden = true;
  layer.append(picture);

  const s = {
    on: readSetting(KEY + projectId, "on") !== "off",
    available: false,
    blank: null,  // the address of the last region picture that marked nothing
    asked: false,
    isBlank: readsBlank,
    picture,
    projectId,
    onChange,
    onBlocked,
  };
  let current = null;
  picture.addEventListener("load", () => regionLoaded(s));
  picture.addEventListener("error", () => {
    s.available = false;
    picture.hidden = true;
    report(s);
  });

  return {
    isOn: () => s.on,
    toggle() {
      if (!s.available) {
        onBlocked(t("ui.anomaly.region.none"));
        return;
      }
      s.on = !s.on;
      s.asked = s.on;
      writeSetting(KEY + projectId, s.on ? "on" : "off");
      paintRegion(s, current);
    },
    setImage(image) {
      s.asked = false;
      current = image?.id ?? null;
      s.available = Boolean(image && image.masks > 0);
      paintRegion(s, current);
    },
  };
}
