/**
 * The elements of click-to-segment: the markers, the option strip, the pill and the list of candidates.
 * @module components/shapes/sam-dom
 */

import { el } from "../../shell/dom.js";
import { icon } from "../../shell/icons.js";
import { writeSetting } from "../../shell/store.js";
import { DEFAULT_ENGINE, KEEP_KEY, MODE_KEY } from "./sam-config.js";
import { letGo } from "./sam-helpers.js";
import { cancelJob, discard, prepare } from "./sam-job.js";
import { accept } from "./sam-keep.js";
import { choose, paintEngines, paintOptions, setEngine } from "./sam-paint.js";

/**
 * Build the markers over the image, the option strip, the pill that shows the preparation and the list of candidates.
 * @param {Object} s - the state of the tool.
 */
export function buildSamDom(s) {
  s.markers = el("div", { class: "sam-markers" });
  s.boxMark = el("span", { class: "sam-box", hidden: true, "aria-hidden": "true" });
  s.preview = el("canvas", { class: "sam-preview", hidden: true, "aria-hidden": "true" });
  s.surface.append(s.preview, s.boxMark, s.markers);
  s.pointsButton = el("button", { type: "button", class: "segmented-btn sam-mode", "data-mode": "points" });
  s.boxButton = el("button", { type: "button", class: "segmented-btn sam-mode", "data-mode": "box" });
  s.modes = el("div", { class: "segmented sam-modes", role: "group" }, s.pointsButton, s.boxButton);
  s.keepMask = el("button", { type: "button", class: "segmented-btn sam-keep-btn", "data-keep": "mask" });
  s.keepPolygon = el("button", { type: "button", class: "segmented-btn sam-keep-btn", "data-keep": "polygon" });
  s.keeps = el("div", { class: "segmented sam-keeps", role: "group" }, s.keepMask, s.keepPolygon);
  s.enginePicker = el("div", { class: "segmented sam-engines", role: "group", hidden: true });
  s.signButton = el("button", { type: "button", class: "btn btn-secondary btn-sm sam-sign", "aria-pressed": "false" });
  s.acceptButton = el("button", { type: "button", class: "btn btn-primary btn-sm sam-accept", disabled: true });
  s.discardButton = el("button", { type: "button", class: "btn btn-secondary btn-sm sam-discard", disabled: true });
  s.strip = el("span", { class: "sam-strip", role: "status", hidden: true });
  s.retryButton = el("button", { type: "button", class: "btn btn-secondary btn-sm sam-retry", hidden: true });
  s.regionButton = el("button", { type: "button", class: "btn btn-link btn-sm sam-region", hidden: true });
  s.options = el("div", { class: "sam-options", hidden: true }, s.modes, s.keeps, s.enginePicker, s.signButton, s.acceptButton, s.discardButton, s.strip, s.retryButton, s.regionButton);
  s.pillText = el("span", { class: "sam-pill-text" });
  s.pillCancel = el("button", { type: "button", class: "btn btn-ghost btn-sm sam-pill-cancel" });
  s.pillRuns = el("button", { type: "button", class: "btn btn-ghost btn-sm sam-pill-runs", hidden: true });
  s.pill = el("div", { class: "sam-pill", role: "status", hidden: true }, el("span", { class: "sam-spin", "aria-hidden": "true" }, icon("spinner")), s.pillText, s.pillRuns, s.pillCancel);
  s.popoverList = el("div", { class: "sam-candidate-list", role: "radiogroup" });
  s.popoverHint = el("span", { class: "sam-candidate-hint" });
  s.popover = el("div", { class: "sam-candidates", hidden: true }, s.popoverList, s.popoverHint);
  (s.host.frame ?? s.surface).append(s.pill, s.popover);
}

/**
 * Wire the buttons of the option strip, the pill and the candidates.
 * @param {Object} s - the state of the tool.
 */
export function wireSamOptions(s) {
  s.modes.addEventListener("click", (event) => {
    const button = event.target.closest(".sam-mode");
    if (button) {
      s.mode = button.dataset.mode;
      writeSetting(MODE_KEY, s.mode);
      paintOptions(s);
      letGo(event, button);
    }
  });
  s.keeps.addEventListener("click", (event) => {
    const button = event.target.closest(".sam-keep-btn");
    if (button) {
      s.keep = button.dataset.keep;
      writeSetting(KEEP_KEY, s.keep);
      paintOptions(s);
      letGo(event, button);
    }
  });
  s.enginePicker.addEventListener("click", (event) => {
    const button = event.target.closest(".sam-engine");
    if (button && button.dataset.engine !== s.engine) {
      setEngine(s, button.dataset.engine);
      letGo(event, button);
    }
  });
  s.signButton.addEventListener("click", (event) => {
    s.negative = !s.negative;
    paintOptions(s);
    letGo(event, s.signButton);
  });
  s.acceptButton.addEventListener("click", () => accept(s));
  s.discardButton.addEventListener("click", () => discard(s));
  s.retryButton.addEventListener("click", () => prepare(s, false));
  s.regionButton.addEventListener("click", () => s.host.useRegion());
  s.pillCancel.addEventListener("click", () => cancelJob(s));
  s.pillRuns.addEventListener("click", () => document.getElementById("activity-button")?.click());
  s.popoverList.addEventListener("click", (event) => {
    const button = event.target.closest(".sam-candidate");
    if (button) {
      choose(s, Number(button.dataset.index));
    }
  });
}

/**
 * Ask the server for the networks it offers.
 * @param {Object} s - the state of the tool.
 */
export function loadEngines(s) {
  if (s.service?.engines) {
    s.service
      .engines()
      .then((list) => {
        s.engines = list ?? [];
        if (!s.engines.some((item) => item.component === s.engine)) {
          s.engine = DEFAULT_ENGINE;
        }
        paintEngines(s);
      })
      .catch(() => undefined);
  }
}
