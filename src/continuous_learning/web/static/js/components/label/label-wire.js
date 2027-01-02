/**
 * What connects the Label screen to the person: the buttons, the keys, the focus and the language.
 * @module components/label/label-wire
 */

import { registerScopedHotkeys } from "../../shell/hotkeys.js";
import { t } from "../../shell/i18n.js";
import { KEY_CAPS, keyMatch, pageKey } from "../../shell/key-catalog.js";
import { writeSetting } from "../../shell/store.js";
import { anchorToasts } from "../../shell/toast.js";
import { flagKey } from "./label-flags.js";
import { noteKey } from "./label-notes.js";
import { setFullKey } from "./label-fullscreen.js";
import { wireGoto } from "./label-goto.js";
import { accept, assign, canAccept, clearLabel, hasSuggestion, redo, reject, suggestionLoading, takeLabel, undo } from "./label-answer.js";
import { confirmCheck, isChecking, paintCheck, paintWhich } from "./label-check.js";
import { readNewClasses } from "./label-classes.js";
import { AUTO_KEY } from "./label-config.js";
import { isLetter } from "./label-helpers.js";
import { markNone, setOf } from "./label-multi.js";
import { openSearch, paintDimensions, setQueueOpen } from "./label-nav.js";
import { paintCurrent, paintQueue, paintSave, paintScope, paintZoom } from "./label-paint.js";
import { chooseReview, openBatch, refreshSummary } from "./label-review.js";
import { q } from "./label-state.js";

/**
 * Wire the buttons of the screen: first, previous, the position, next and last, zoom, undo, redo, clear, the queue and auto-advance.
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
  q(s, "#label-redo").addEventListener("click", () => redo(s));
  q(s, "#label-clear").addEventListener("click", () => clearLabel(s));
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
      { ...pageKey("label.pick"), description: () => (s.multi ? t("ui.label.keys.toggle") : t("ui.label.keys.pick")), handler: (event) => pickClass(s, event) },
      ...(s.multi ? [{ ...pageKey("label.none"), description: () => t("ui.label.keys.none"), handler: () => markNone(s, "key") }] : []),
      { ...pageKey("label.recent"), description: () => t("ui.label.keys.recent"), handler: (event) => pickRecent(s, event) },
      { ...pageKey("label.previous"), description: () => t("ui.label.keys.previous"), handler: () => s.queue.move(-1) },
      { ...pageKey("label.next"), description: () => t("ui.label.keys.next"), handler: () => s.queue.move(1) },
      { ...pageKey("label.first"), description: () => t("ui.label.keys.first"), handler: () => s.queue.goTo(0) },
      { ...pageKey("label.last"), description: () => t("ui.label.keys.last"), handler: () => s.queue.goTo(Infinity) },
      { ...keyMatch("label.frame", () => s.frames.active()), description: () => t("ui.label.keys.frame"), handler: (event) => s.frames.step(event.code === "Period" ? 1 : -1) },
      { ...pageKey("label.clear"), description: () => t("ui.label.keys.clear"), handler: () => clearLabel(s) },
      { ...pageKey("label.undo"), description: () => t("ui.label.keys.undo"), handler: () => undo(s) },
      { ...pageKey("box.redo"), description: () => t("ui.boxes.keys.redo"), handler: () => redo(s) },
      { ...pageKey("box.redo_y"), description: () => t("ui.boxes.keys.redo"), handler: () => redo(s) },
      { ...pageKey("label.search"), description: () => t("ui.label.keys.search"), handler: () => openSearch(s) },
      { ...pageKey("label.zoom_in"), description: () => t("ui.label.keys.zoom_in"), handler: () => s.canvas.zoomBy(1) },
      { ...pageKey("label.zoom_out"), description: () => t("ui.label.keys.zoom_out"), handler: () => s.canvas.zoomBy(-1) },
      { ...pageKey("label.fit"), description: () => t("ui.label.keys.fit"), handler: () => s.canvas.fit() },
      { match: (event) => event.key === "Enter" && !event.shiftKey && (canAccept(s) || suggestionLoading(s)) && !event.target.closest?.("button, a, summary"), label: KEY_CAPS.enter, description: () => t("ui.label.keys.accept"), handler: () => accept(s) },
      { ...pageKey("label.accept"), description: () => t("ui.label.keys.accept"), handler: () => accept(s) },
      // X answers a suggestion wherever one is on screen, so it never falls into the class search
      { ...keyMatch("label.reject", () => s.filter.kind === "review" || hasSuggestion(s)), description: () => t("ui.review.keys.reject"), handler: () => reject(s) },
      { ...keyMatch("label.undo_answer", () => s.filter.kind === "review"), description: () => t("ui.review.keys.undo"), handler: () => undo(s) },
      { ...keyMatch("label.accept_likely", () => s.filter.kind === "review"), description: () => t("ui.label.keys.accept_likely"), handler: () => openBatch(s) },
      { ...keyMatch("label.newer", () => s.reviewFilter.newer() !== null), description: () => t("ui.review.keys.newer"), handler: () => s.reviewFilter.show() },
      { ...pageKey("label.open_review"), description: () => t("ui.review.keys.open"), handler: () => openReview(s) },
      ...(s.where ? [{ ...pageKey("label.where"), description: () => t("ui.anomaly.where.key"), handler: () => s.where.toggle() }] : []),
      ...(s.region ? [{ ...pageKey("label.region"), description: () => t("ui.anomaly.region.key"), handler: () => s.region.toggle() }] : []),
      { ...keyMatch("label.confirm", () => isChecking(s)), description: () => t("ui.label.keys.confirm"), handler: () => confirmCheck(s) },
      flagKey(s),  // Shift + M, before the letters that start the class search
      noteKey(s),  // Shift + T, likewise
      { ...keyMatch("label.type", () => true), match: isLetter, description: () => t("ui.label.keys.type"), handler: (event) => openSearch(s, event.key) },
    ],
    s.signal,
  );
}

/**
 * A digit key gives the image the class at that place in the class list.
 * @param {Object} s - the state of the screen.
 * @param {KeyboardEvent} event - the key ("Digit3" picks the third class).
 */
function pickClass(s, event) {
  const item = s.classes[Number(event.code.slice(-1)) - 1];
  if (item) {
    assign(s, item, "key");
  }
}

/**
 * Shift and a digit give the image one of the classes used lately.
 * @param {Object} s - the state of the screen.
 * @param {KeyboardEvent} event - the key (Shift + 1 picks the class used last).
 */
function pickRecent(s, event) {
  const item = s.byId.get(s.recent[Number(event.code.slice(-1)) - 1]);
  if (item) {
    assign(s, item, "key");
  }
}

/**
 * Open the suggestions to review, when a learned version made them.
 * @param {Object} s - the state of the screen.
 */
function openReview(s) {
  if (s.hasModel) {
    chooseReview(s, { segment: "review" });
  }
}

/**
 * The tab got the focus again: read the counts and the label of the image again.
 * @param {Object} s - the state of the screen.
 */
function onFocus(s) {
  refreshSummary(s);
  readNewClasses(s);
  const image = s.queue.current();
  if (image) {
    const wrote = s.session.changes();
    s.session.load(image.id).then((info) => {
      const same = s.queue.current()?.id === image.id && s.session.changes() === wrote;  // a write queued since is newer
      if (!s.signal.aborted && same && takeLabel(s, image, info)) {
        s.picker.setCurrent(s.multi ? (setOf(image) ?? []) : info.classId);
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
  s.info.refresh();
  paintQueue(s);
  paintZoom(s, s.canvas.zoom());
  paintSave(s, q(s, "#label-save").dataset.state ?? "saved");
  paintCurrent(s);
  paintDimensions(s, s.queue.current());
  s.learn.refreshTexts();
  paintWhich(s);
  paintCheck(s);
  s.goal.refresh();
  s.notes.refresh();
  s.where?.refresh();
  s.frames?.refresh();
  s.range?.refresh();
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
 * Keep the height of the classes in `--dock-block-size` of the screen: on a phone they are docked above the bottom
 * bar, and the stylesheet sizes the image so that the pinned image and its tools end above them.
 * @param {Object} s - the state of the screen.
 */
function trackDock(s) {
  const app = q(s, "#label-app");
  const dock = q(s, "#label-picker-host");
  const observer = new ResizeObserver(() => app.style.setProperty("--dock-block-size", `${dock.offsetHeight}px`));
  observer.observe(dock);
  s.signal.addEventListener("abort", () => observer.disconnect(), { once: true });
}

/**
 * Show the screen: the page is made visible, the workspace flag set and the first state drawn.
 * @param {Object} s - the state of the screen.
 */
export function showScreen(s) {
  q(s, "#label-app").hidden = false;
  q(s, "#label-app").dataset.kind = "classes";  // on a phone the stylesheet docks the classes above the bottom bar
  trackDock(s);
  document.body.dataset.workspace = "label";  // the stylesheet makes the page as tall as the window while it is set
  setFullKey(q(s, "#label-full"), false);  // a letter starts the search of a class here, not F
  s.signal.addEventListener("abort", () => delete document.body.dataset.workspace, { once: true });
  anchorToasts(q(s, ".label-toolbar"), s.signal, q(s, ".label-classes"));  // the messages (and their Undo) sit over the side panel, off the image
  setQueueOpen(s, s.queueOpen);
  paintScope(s);
  paintZoom(s, 1);
  paintSave(s, "saved");
}
