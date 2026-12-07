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
  let on = readSetting(KEY + projectId, "on") !== "off";
  let available = false;
  const picture = el("img", { class: "anomaly-region", alt: "", "aria-hidden": "true", draggable: "false" });
  picture.hidden = true;
  layer.append(picture);

  /**
   * Show or hide the region and tell the page.
   * @param {string|null} imageId - the image whose region to draw, or null for none.
   */
  function paint(imageId) {
    const shown = on && available && imageId !== null;
    if (shown) {
      picture.src = `/api/projects/${projectId}/images/${imageId}/defect-region.png`;
    }
    picture.hidden = !shown;
    onChange({ on, available });
  }

  let current = null;
  picture.addEventListener("error", () => {
    available = false;
    picture.hidden = true;
    onChange({ on, available });
  });

  return {
    isOn: () => on,
    toggle() {
      if (!available) {
        onBlocked(t("ui.anomaly.region.none"));
        return;
      }
      on = !on;
      writeSetting(KEY + projectId, on ? "on" : "off");
      paint(current);
    },
    setImage(image) {
      current = image?.id ?? null;
      available = Boolean(image && image.masks > 0);
      paint(current);
    },
  };
}
