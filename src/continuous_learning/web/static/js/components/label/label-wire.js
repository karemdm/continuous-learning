/**
 * What connects the Label screen to the person: the buttons, the keys, the focus and the language.
 * @module components/label/label-wire
 */

import { registerScopedHotkeys } from "../../shell/hotkeys.js";
import { t } from "../../shell/i18n.js";
import { writeSetting } from "../../shell/store.js";
import { anchorToasts } from "../../shell/toast.js";
import { flagKey } from "../label-flags.js";
import { wireGoto } from "../label-goto.js";
import { accept, assign, canAccept, clearLabel, reject, takeLabel, undo } from "./label-answer.js";
import { confirmCheck, isChecking, paintCheck, paintWhich } from "../label-check.js";
import { AUTO_KEY, DIGIT } from "./label-config.js";
import { isAcceptKey, isLetter } from "./label-helpers.js";
import { openSearch, setQueueOpen } from "./label-nav.js";
import { paintCurrent, paintQueue, paintSave, paintScope, paintZoom } from "./label-paint.js";
import { chooseReview, refreshSummary } from "./label-review.js";
import { q } from "./label-state.js";

/**
 * Wire the buttons of the screen: first, previous, the position, next and last, zoom, undo, clear, the queue and auto-advance.
 * @param {Object} s - the state of the screen.
 */
export function wireButtons(s) {
  // ---------- buttons ----------
  q(s, "#label-prev").addEventListener("click", () => s.queue.move(-1));
  q(s, "#label-next").addEventListener("click", () => s.queue.move(1));
  wireGoto((selector) => q(s, selector), s.queue);
  q(s, "#label-zoom-in").addEventListener("click", () => s.canvas.zoomBy(1));
  q(s, "#label-zoom-out").addEventListener("click", () => s.canvas.zoomBy(-1));
  q(s, "#label-fit").addEventListener("click", () => s.canvas.fit());
  q(s, "#label-undo").addEventListener("click", () => undo(s));
  q(s, "#label-clear").addEventListener("click", () => clearLabel(s));
  q(s, "#label-queue-close").addEventListener("click", () => setQueueOpen(s, false));
  s.auto = q(s, "#label-advance");
  s.auto.checked = s.autoAdvance;
  s.auto.addEventListener("change", () => {
    s.autoAdvance = s.auto.checked;
    writeSetting(AUTO_KEY, s.autoAdvance ? "on" : "off");
  });
}

/**
 * Register the keys of the screen (listed in the shortcuts dialog, switched off by the Settings choice).
 * @param {Object} s - the state of the screen.
 */
export function registerKeys(s) {
  // ---------- keys (listed in the shortcuts dialog, switched off by the Settings choice) ----------
  registerScopedHotkeys(
    [
      { match: (event) => DIGIT.test(event.code) && !event.shiftKey, label: "1–9", description: () => t("ui.label.keys.pick"), handler: (...args) => registerKeysHandler(s, ...args) },
      { match: (event) => DIGIT.test(event.code) && event.shiftKey, label: "Shift + 1–9", description: () => t("ui.label.keys.recent"), handler: (...args) => registerKeysHandler2(s, ...args) },
      { codes: ["ArrowLeft"], label: "←", description: () => t("ui.label.keys.previous"), handler: () => s.queue.move(-1) },
      { codes: ["ArrowRight"], label: "→", description: () => t("ui.label.keys.next"), handler: () => s.queue.move(1) },
      { codes: ["Home"], label: "Home", description: () => t("ui.label.keys.first"), handler: () => s.queue.goTo(0) },
      { codes: ["End"], label: "End", description: () => t("ui.label.keys.last"), handler: () => s.queue.goTo(Infinity) },
      { codes: ["Backspace", "Delete"], label: "Backspace / Delete", description: () => t("ui.label.keys.clear"), handler: () => clearLabel(s) },
      { codes: ["KeyZ"], mod: true, label: "Ctrl / ⌘ + Z", description: () => t("ui.label.keys.undo"), handler: () => undo(s) },
      { match: (event) => event.key === "/" && !event.shiftKey, label: "/", description: () => t("ui.label.keys.search"), handler: () => openSearch(s) },
      { match: (event) => event.key === "+" || event.key === "=", label: "+", description: () => t("ui.label.keys.zoom_in"), handler: () => s.canvas.zoomBy(1) },
      { match: (event) => event.key === "-" || event.key === "_", label: "−", description: () => t("ui.label.keys.zoom_out"), handler: () => s.canvas.zoomBy(-1) },
      { codes: ["Digit0", "Numpad0"], label: "0", description: () => t("ui.label.keys.fit"), handler: () => s.canvas.fit() },
      { match: (event) => event.key === "Enter" && !event.shiftKey && canAccept(s) && !event.target.closest?.("button, a, summary"), label: "Enter", description: () => t("ui.label.keys.accept"), handler: () => accept(s) },
      { match: isAcceptKey, label: "A", description: () => t("ui.label.keys.accept"), handler: () => accept(s) },
      { match: (event) => event.code === "KeyX" && !event.shiftKey && s.filter.kind === "review", label: "X", description: () => t("ui.review.keys.reject"), handler: () => reject(s) },
      { match: (event) => event.code === "KeyU" && !event.shiftKey && s.filter.kind === "review", label: "U", description: () => t("ui.review.keys.undo"), handler: () => undo(s) },
      { match: (event) => event.code === "KeyN" && event.shiftKey && s.reviewFilter.newer() !== null, label: "Shift + N", description: () => t("ui.review.keys.newer"), handler: () => s.reviewFilter.show() },
      { match: (event) => event.code === "KeyR" && event.shiftKey, label: "Shift + R", description: () => t("ui.review.keys.open"), handler: () => registerKeysHandler3(s) },
      ...(s.where ? [{ match: (event) => event.code === "KeyM" && !event.shiftKey, label: "M", description: () => t("ui.anomaly.where.key"), handler: () => s.where.toggle() }] : []),
      ...(s.region ? [{ match: (event) => event.code === "KeyD" && !event.shiftKey, label: "D", description: () => t("ui.anomaly.region.key"), handler: () => s.region.toggle() }] : []),
      { match: (event) => event.code === "KeyC" && !event.shiftKey && isChecking(s), label: "C", description: () => t("ui.label.keys.confirm"), handler: () => confirmCheck(s) },
      flagKey(s),  // Shift + M, before the letters that start the class search
      { match: isLetter, label: "A–Z", description: () => t("ui.label.keys.type"), handler: (event) => openSearch(s, event.key) },
    ],
    s.signal,
  );
}

/**
 * The `handler` callback of `registerKeys`.
 * @param {Object} s - the state of the screen.
 * @param {...*} args - what the caller passes.
 */
function registerKeysHandler(s, event) {
  const item = s.classes[Number(event.code.slice(-1)) - 1]; if (item) { assign(s, item, "key"); }
}

/**
 * The `handler` callback of `registerKeys`.
 * @param {Object} s - the state of the screen.
 * @param {...*} args - what the caller passes.
 */
function registerKeysHandler2(s, event) {
  const item = s.byId.get(s.recent[Number(event.code.slice(-1)) - 1]); if (item) { assign(s, item, "key"); }
}

/**
 * The `handler` callback of `registerKeys`.
 * @param {Object} s - the state of the screen.
 */
function registerKeysHandler3(s) {
  if (s.hasModel) { chooseReview(s, { segment: "review" }); }
}

/**
 * The tab got the focus again: read the counts and the label of the image again.
 * @param {Object} s - the state of the screen.
 */
function onFocus(s) {
  refreshSummary(s);
  const image = s.queue.current();
  if (image) {
    s.session.load(image.id).then((info) => {
      if (!s.signal.aborted && s.queue.current()?.id === image.id && takeLabel(s, image, info)) {
        s.picker.setCurrent(info.classId);
        paintCurrent(s);
      }
    }, () => undefined);
  }
}

/**
 * The language changed: write the texts of every part again.
 * @param {Object} s - the state of the screen.
 */
function onLanguage(s) {
    paintScope(s);
    s.progress.refresh();
    s.filters.refresh();
    s.reviewFilter.refresh();
    s.picker.refresh();
    s.queue.refresh();
    s.legend.refresh();
    s.rail.refresh();
    s.tabs.refresh();
    s.tune.refresh();
    paintQueue(s);
    paintZoom(s, s.canvas.zoom());
    paintSave(s, q(s, "#label-save").dataset.state ?? "saved");
    paintCurrent(s);
    s.learn.refreshTexts();
    paintWhich(s);
    paintCheck(s);
  }

/**
 * Listen to the focus of the tab and to the change of the language.
 * @param {Object} s - the state of the screen.
 */
export function wireEvents(s) {
  window.addEventListener("focus", () => onFocus(s), { signal: s.signal });
  document.addEventListener("cl:language", () => onLanguage(s), { signal: s.signal });
}

/**
 * Show the screen: the page is made visible, the workspace flag set and the first state drawn.
 * @param {Object} s - the state of the screen.
 */
export function showScreen(s) {
  q(s, "#label-app").hidden = false;
  document.body.dataset.workspace = "label";  // the stylesheet makes the page as tall as the window while it is set
  s.signal.addEventListener("abort", () => delete document.body.dataset.workspace, { once: true });
  anchorToasts(q(s, ".label-toolbar"), s.signal);  // the messages (and their Undo) sit above the toolbar, left, off the class panel
  setQueueOpen(s, s.queueOpen);
  paintScope(s);
  paintZoom(s, 1);
  paintSave(s, "saved");
}
