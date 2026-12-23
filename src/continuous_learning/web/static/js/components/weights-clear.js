/**
 * Models > Versions: one muted line, shown only when downloaded pretrained weights are used by no version, with a link
 * to App settings, where they are cleared. It reads `GET /api/storage/weights`; the clearing itself lives in App settings only.
 * @module components/weights-clear
 */

import { ApiError, api } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";

/**
 * Create the line.
 * @returns {{element: HTMLElement, refresh: Function}} the line and a function that reads the weights again.
 */
export function createWeightsClear() {
  const s = { seq: 0 };
  s.element = el("p", { class: "muted weights-clear", "data-weights-clear": "", hidden: true });
  return { element: s.element, refresh: () => refresh(s) };
}

/**
 * Read the weights and draw the line (hidden when every downloaded file is used by a version).
 * @param {Object} s - the state of the line.
 * @returns {Promise<void>} resolves when drawn.
 */
async function refresh(s) {
  s.seq += 1;
  const mine = s.seq;
  let data;
  try {
    data = await api("/api/storage/weights", { quiet: true });
  } catch (failure) {
    if (failure instanceof ApiError) {
      return;
    }
    throw failure;
  }
  if (mine === s.seq) {
    draw(s, data);  // an older answer never replaces a newer one
  }
}

/**
 * Draw the count of unused weights and the link to App settings.
 * @param {Object} s - the state of the line.
 * @param {Object} data - the answer of `GET /api/storage/weights`.
 */
function draw(s, data) {
  const count = data.files.filter((file) => !file.used).length;
  s.element.hidden = count === 0;
  s.element.replaceChildren(
    el("span", { text: t("ui.models.weights.unused_count", { count }) }),
    " ",
    el("a", { href: "#/settings", "data-weights-settings": "", text: t("ui.models.weights.open_settings") }),
  );
}
