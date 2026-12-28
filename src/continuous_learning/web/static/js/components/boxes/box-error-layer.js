/**
 * The layer of errors of Label for boxes (read only): where the version that made the suggestions disagrees with the
 * boxes a person drew on the image on screen. The boxes of the model that are extra, duplicated, of the wrong class or
 * badly fitted are drawn dashed, the boxes of the person the model missed are drawn solid, and every one carries a
 * badge with an icon and a word (never colour alone). Nothing here writes a label, a suggestion or a threshold, and an
 * image still kept to measure stays blind (the server answers `available: false` for it).
 * @module components/boxes/box-error-layer
 */

import { api } from "../../shell/api.js";
import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { countParts, kindGlyph } from "./box-errors.js";

/**
 * Work out what the layer draws for an image.
 * @param {Object} row - the `image` of the answer (`reference`, `model`, `errors`).
 * @returns {Array<{kind: string, side: "model"|"reference", bbox: number[]}>} one entry per box in error.
 */
function drawnErrors(row) {
  const out = [];
  for (const error of row?.errors ?? []) {
    if (error.kind === "missed") {
      out.push({ kind: error.kind, side: "reference", bbox: row.reference[error.reference].bbox });
    } else if (row.model[error.prediction]) {
      out.push({ kind: error.kind, side: "model", bbox: row.model[error.prediction].bbox });
    }
  }
  return out;
}

/**
 * Draw the badge of one box in error.
 * @param {Object} item - what `drawnErrors` gave.
 * @returns {HTMLElement} the badge, at the top left of the box.
 */
function badgeOf(item) {
  return el("span", { class: `er-badge er-badge-${item.side}`, style: `left:${item.bbox[0] * 100}%;top:${item.bbox[1] * 100}%` }, kindGlyph(item.kind), el("span", { text: t(`ui.evaluate.errors.kind.${item.kind}`) }));
}

/**
 * Draw what the answer says, or nothing.
 * @param {Object} s - the state of the layer.
 * @param {Object|null} row - the `image` of the answer, or null.
 */
function paintErrors(s, row) {
  const items = drawnErrors(row);
  s.surface.replaceChildren(...items.flatMap((item) => [
    el("div", { class: `er-box er-box-${item.side}`, style: `left:${item.bbox[0] * 100}%;top:${item.bbox[1] * 100}%;width:${item.bbox[2] * 100}%;height:${item.bbox[3] * 100}%` }),
    badgeOf(item),
  ]));
  const parts = countParts(row?.counts);
  s.summary.hidden = !s.on || row === null;
  s.summary.textContent = parts.length === 0 ? t("ui.labelerrors.none") : parts.map((part) => `${s.words(`ui.evaluate.errors.kind.${part.kind}`)} ${part.count}`).join(", ");
  s.onChange();
}

/**
 * Read the errors of the image on screen and draw them (nothing is drawn while the layer is off).
 * @param {Object} s - the state of the layer.
 * @returns {Promise<void>} resolves when drawn.
 */
async function refreshErrors(s) {
  const id = s.imageId();
  s.serial += 1;
  const mine = s.serial;
  if (!s.on || s.model === null || id === null) {
    paintErrors(s, null);
    return;
  }
  try {
    const answer = await api(`${s.base}/models/${s.model}/image-errors/${id}`, { quiet: true });
    if (mine === s.serial) {
      paintErrors(s, answer.image);
      s.summary.hidden = false;
      if (!answer.available) {
        s.summary.textContent = t("ui.labelerrors.unavailable");
      }
    }
  } catch (cause) {
    if (mine === s.serial) {
      paintErrors(s, null);
      s.summary.hidden = false;
      s.summary.textContent = t("ui.labelerrors.failed");
    }
  }
}

/**
 * Show or hide the toggle for a version.
 * @param {Object} s - the state of the layer.
 * @param {number|null} number - the version whose answers are on screen, or null for none.
 */
function setErrorModel(s, number) {
  s.model = s.comparable ? number : null;
  s.number = number;
  s.button.hidden = s.model === null;
  paintToggleWords(s);
  refreshErrors(s);
}

/**
 * Write the texts of the toggle (its label and its title) for the version it was last given.
 * @param {Object} s - the state of the layer.
 */
function paintToggleWords(s) {
  s.label.textContent = t("ui.labelerrors.toggle", { model: s.number ?? "" });
  s.button.title = s.words("ui.labelerrors.hint", { model: s.number ?? "" });
  s.button.setAttribute("aria-label", s.button.title);
}

/**
 * Create the layer and its toggle.
 * @param {Object} options - how it works.
 * @param {HTMLElement} options.host - the `errors` layer of the canvas.
 * @param {string} options.base - the path of the type of the project (`/api/projects/<id>/types/<type>`).
 * @param {Function} options.imageId - gives the id of the image on screen, or null.
 * @param {Function} options.onChange - called when the layer or its summary changed.
 * @param {Function} [options.words] - translates a text key (`wordsFor` of `shape-words.js` says shapes, not boxes, in a
 *   segmentation type).
 * @param {boolean} [options.comparable] - false where the server has no comparison (shapes): the toggle never shows.
 * @returns {Object} `button` (the toggle), `summary` (the line of counts), `setModel`, `refresh`, `retext`, `setPeek`, `setZoom`.
 */
export function createErrorLayer({ host, base, imageId, onChange, words = t, comparable = true }) {
  const surface = el("div", { class: "er-surface" });
  host.append(surface);
  const label = el("span");
  const button = el("button", { type: "button", class: "btn btn-ghost label-errors", id: "label-errors", hidden: true, "aria-pressed": "false", "aria-keyshortcuts": "W" }, icon("warning"), label);
  const summary = el("p", { class: "muted er-summary", role: "status", hidden: true });
  const s = { model: null, number: null, on: false, serial: 0, surface, summary, button, label, base, imageId, onChange, words, comparable };

  button.addEventListener("click", () => {
    s.on = !s.on;
    button.setAttribute("aria-pressed", String(s.on));
    refreshErrors(s);
  });
  return {
    button,
    summary,
    setModel: (number) => setErrorModel(s, number),
    refresh: () => refreshErrors(s),
    /** Write the texts of the toggle and the summary again after a change of the language. */
    retext() {
      paintToggleWords(s);
      refreshErrors(s);
    },
    /**
     * Hide the layer while H is held, or show it again.
     * @param {boolean} hidden - true to hide.
     */
    setPeek(hidden) {
      host.classList.toggle("is-peek", hidden);
    },
    /**
     * Keep the lines a constant number of screen pixels.
     * @param {number} zoom - the zoom of the canvas (1 is "fit").
     */
    setZoom(zoom) {
      host.style.setProperty("--zoom", String(zoom));
    },
    /**
     * Tell whether the layer is on.
     * @returns {boolean} true when it draws.
     */
    isOn() {
      return s.on;
    },
    /**
     * Turn the layer on or off as the toggle does.
     */
    toggle() {
      button.click();
    },
  };
}
