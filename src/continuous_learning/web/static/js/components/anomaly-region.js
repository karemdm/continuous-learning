/**
 * "Defect region" of the anomaly type: the region of the defect that came with the image (its imported mask) drawn
 * over it in the labels layer of the canvas. It is on by default and remembered per project. The control is
 * disabled, and says why, on an image that came with no mask. The region is only shown: the anomaly type learns the
 * side of a whole image, so there is nothing to draw or edit here.
 * @module components/anomaly-region
 */

import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { readSetting, writeSetting } from "../shell/store.js";

const KEY = "region_";

/**
 * Show or hide the region and tell the page.
 * @param {Object} s - the state of the control: `on`, `available`, `picture`, `projectId` and `onChange`.
 * @param {string|null} imageId - the image whose region to draw, or null for none.
 */
function paintRegion(s, imageId) {
  const shown = s.on && s.available && imageId !== null;
  if (shown) {
    s.picture.src = `/api/projects/${s.projectId}/images/${imageId}/defect-region.png`;
  }
  s.picture.hidden = !shown;
  s.onChange({ on: s.on, available: s.available });
}

/**
 * Create "Defect region" for a project.
 * @param {Object} options - how it works.
 * @param {string} options.projectId - the project (the choice is remembered for it).
 * @param {HTMLElement} options.layer - the labels layer of the canvas.
 * @param {Function} options.onChange - called with `{on, available}` when the state of the control changes: `on` is
 *   whether the region is drawn, `available` whether the image on screen came with a mask.
 * @param {Function} options.onBlocked - called with the text that says why there is no region, when the person asks for it
 *   and the image has no mask.
 * @returns {{isOn: Function, toggle: Function, setImage: Function}} whether the region is on,
 *   `toggle()` (when the image has no mask nothing changes and `onBlocked` gets the reason), and `setImage(image)` (the image on screen with its
 *   `id` and `masks`, or null).
 */
export function createAnomalyRegion({ projectId, layer, onChange, onBlocked }) {
  const picture = el("img", { class: "anomaly-region", alt: "", "aria-hidden": "true", draggable: "false" });
  picture.hidden = true;
  layer.append(picture);

  const s = { on: readSetting(KEY + projectId, "on") !== "off", available: false, picture, projectId, onChange };
  let current = null;
  picture.addEventListener("error", () => {
    s.available = false;
    picture.hidden = true;
    onChange({ on: s.on, available: s.available });
  });

  return {
    isOn: () => s.on,
    toggle() {
      if (!s.available) {
        onBlocked(t("ui.anomaly.region.none"));
        return;
      }
      s.on = !s.on;
      writeSetting(KEY + projectId, s.on ? "on" : "off");
      paintRegion(s, current);
    },
    setImage(image) {
      current = image?.id ?? null;
      s.available = Boolean(image && image.masks > 0);
      paintRegion(s, current);
    },
  };
}
