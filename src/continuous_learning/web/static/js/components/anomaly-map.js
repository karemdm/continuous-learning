/**
 * "Show where" of the anomaly type: the score map of the image on screen drawn over it in the heatmap layer of the
 * canvas, with the legend of the ramp in words beside the image (never over it) and a slider for the opacity of the
 * map, so the part shows through. The map is off by default; both choices are remembered per project. The map is read
 * from `GET .../maps/{image}` once the project has a version; a map is never stretched per image (the server places
 * the values on the scale of the version). When there is no map the control stays visible and says why: the image is kept to
 * measure, there is no version yet, or the version did not score this image.
 * @module components/anomaly-map
 */

import { ApiError, api } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { HEAT_TOKENS, gridPixels, parseHex } from "../shell/heat.js";
import { t } from "../shell/i18n.js";
import { readSetting, writeSetting } from "../shell/store.js";

const KEY = "where_";
const OPACITY_KEY = "where_opacity_";
const OPACITY = { min: 10, max: 90, step: 5, start: 40 };  // percent
const REASONS = {
  kept_to_measure: "ui.anomaly.where.kept_to_measure",
  no_version: "ui.anomaly.where.no_version",
  labeled: "ui.anomaly.where.labeled",
  no_map: "ui.anomaly.where.no_map",
};

/**
 * Read the stops of the ramp from the tokens of the theme in use.
 * @returns {number[][]} the seven colours.
 */
function stops() {
  const style = getComputedStyle(document.documentElement);
  return HEAT_TOKENS.map((name) => parseHex(style.getPropertyValue(name)));
}

/**
 * Draw a map: one pixel per patch; the browser smooths it over the image.
 * @param {HTMLCanvasElement} canvas - the canvas of the map.
 * @param {{grid: number[], values: number[]}} map - the answer of the maps route.
 */
function drawMap(canvas, { grid, values }) {
  const [rows, columns] = grid;
  canvas.width = columns;
  canvas.height = rows;
  canvas.getContext("2d").putImageData(new ImageData(gridPixels(stops(), values), columns, rows), 0, 0);
}

/**
 * Show or hide the map and the legend and tell the page.
 * @param {Object} s - the state of the control.
 * @param {boolean} shown - a map is drawn.
 */
function paintMap(s, shown) {
  s.canvas.hidden = !shown;
  s.legend.hidden = !shown;
  s.onChange({ on: s.on, reason: s.reason });
}

/**
 * Read the map of the image on screen and draw it (when the control is on).
 * @param {Object} s - the state of the control.
 * @returns {Promise<void>} resolves when it is drawn or the reason it is not is known.
 */
async function refreshMap(s) {
  s.token += 1;
  const mine = s.token;
  s.reason = null;
  if (s.imageId === null || !s.hasVersion()) {
    s.reason = s.imageId === null ? "no_map" : "no_version";  // before the first version there is no map to read
    paintMap(s, false);
    return;
  }
  try {
    const map = await api(`${s.base}/maps/${s.imageId}`, { quiet: true });
    if (mine !== s.token) {
      return;
    }
    if (s.on) {
      drawMap(s.canvas, map);
    }
    paintMap(s, s.on);
  } catch (error) {
    if (mine !== s.token) {
      return;
    }
    s.reason = error instanceof ApiError && error.params?.reason in REASONS ? error.params.reason : "no_map";
    paintMap(s, false);
  }
}

/**
 * Read the opacity of the map kept for a project.
 * @param {string} projectId - the project.
 * @returns {number} the opacity in percent, within the limits of the slider.
 */
function readOpacity(projectId) {
  const kept = Number(readSetting(OPACITY_KEY + projectId, String(OPACITY.start)));
  return Number.isFinite(kept) ? Math.min(OPACITY.max, Math.max(OPACITY.min, kept)) : OPACITY.start;
}

/**
 * Apply an opacity to the map and show it next to the slider.
 * @param {Object} s - the state of the control.
 * @param {number} percent - the opacity in percent.
 */
function applyOpacity(s, percent) {
  s.canvas.style.setProperty("--heat-opacity", String(percent / 100));
  s.slider.value = String(percent);
  s.output.textContent = `${percent}%`;
}

/**
 * Create the legend: the ramp in words and the slider of the opacity.
 * @param {Object} s - the state of the control (gets `slider` and `output`).
 * @param {string} projectId - the project (the opacity is remembered for it).
 * @returns {HTMLElement} the legend, hidden until a map is drawn.
 */
function buildLegend(s, projectId) {
  const ramp = el("div", { class: "legend-ramp", "aria-hidden": "true" });
  const scale = el("div", { class: "legend-scale" }, el("span", { class: "legend-low" }), el("span", { class: "legend-high" }));
  const id = `anomaly-opacity-${projectId}`;
  s.slider = el("input", { type: "range", class: "legend-opacity-range", id, min: String(OPACITY.min), max: String(OPACITY.max), step: String(OPACITY.step) });
  s.output = el("output", { class: "legend-opacity-value", for: id });
  s.slider.addEventListener("input", () => {
    writeSetting(OPACITY_KEY + projectId, s.slider.value);
    applyOpacity(s, Number(s.slider.value));
  });
  const opacity = el("div", { class: "legend-opacity" }, el("div", { class: "legend-opacity-head" }, el("label", { class: "legend-opacity-label", for: id }), s.output), s.slider);
  const legend = el("div", { class: "legend anomaly-legend", role: "group" }, el("span", { class: "legend-title" }), ramp, scale, opacity, el("span", { class: "legend-note" }));
  legend.hidden = true;
  return legend;
}

/**
 * Write the words of the legend in the language in use.
 * @param {HTMLElement} legend - the legend of the map.
 */
function paintLegend(legend) {
  legend.setAttribute("aria-label", t("ui.anomaly.where.legend"));
  legend.querySelector(".legend-title").textContent = t("ui.anomaly.where.legend");
  legend.querySelector(".legend-low").textContent = t("ui.anomaly.where.low");
  legend.querySelector(".legend-high").textContent = t("ui.anomaly.where.high");
  legend.querySelector(".legend-opacity-label").textContent = t("ui.anomaly.where.opacity");
  legend.querySelector(".legend-note").textContent = t("ui.anomaly.where.note");
}

/**
 * Create "Show where" for a project.
 * @param {Object} options - how it works.
 * @param {string} options.projectId - the project (the choice is remembered for it).
 * @param {string} options.base - the type path of the API.
 * @param {HTMLElement} options.layer - the heatmap layer of the canvas.
 * @param {Function} options.onChange - called with `{on, reason}` when the state of the control changes: `on` is
 *   whether the map is drawn, `reason` the key of the text that says why there is no map (null when there is one
 *   or when it was not asked for).
 * @param {Function} options.onBlocked - called with the text that says why there is no map, when the person asks for it
 *   and there is none.
 * @param {Function} [options.hasVersion] - tells whether the project has a version; without one no map is asked for.
 * @returns {{legend: HTMLElement, isOn: Function, toggle: Function, setImage: Function, refresh: Function}} the legend
 *   with the opacity slider (hidden until a map is drawn), whether the map is on, `toggle()` (while there is no map it changes nothing, so the control never
 *   looks pressed without one, and calls `onBlocked` with the text that says why), and `setImage(imageId)` (null when there is no
 *   image), and `refresh()`, which writes the words of the legend again in the language in use.
 */
export function createAnomalyMap({ projectId, base, layer, onChange, onBlocked, hasVersion = () => true }) {
  const canvas = el("canvas", { class: "overlay-heat anomaly-map", "aria-hidden": "true" });
  canvas.hidden = true;
  layer.append(canvas);
  const s = { on: readSetting(KEY + projectId, "off") === "on", imageId: null, token: 0, reason: null, base, canvas, hasVersion, onChange };
  const legend = buildLegend(s, projectId);
  s.legend = legend;
  paintLegend(legend);
  applyOpacity(s, readOpacity(projectId));

  return {
    legend,
    isOn: () => s.on,
    async toggle() {
      if (s.reason !== null) {
        onBlocked(t(REASONS[s.reason] ?? REASONS.no_map));
        return;
      }
      s.on = !s.on;
      writeSetting(KEY + projectId, s.on ? "on" : "off");
      await refreshMap(s);
    },
    setImage(next) {
      s.imageId = next;
      return refreshMap(s);
    },
    reasonText: (key) => t(REASONS[key] ?? REASONS.no_map),
    refresh: () => paintLegend(legend),
  };
}
