/**
 * The placeholder shown while a page reads its data: grey bars in the shape of the screen that is going to open (the
 * rows of a table, the tiles of Data, the stage and the panel of Label, the cards of Train and Evaluate). It appears
 * only after 150 ms when it replaces a page that is still on screen (a page that has just been drawn empty shows it at
 * once), and after 8 s it says the page is still loading and offers
 * "Try again".
 * @module shell/loading
 */

import { el } from "./dom.js";
import { t } from "./i18n.js";

/** The wait before the placeholder is drawn, in milliseconds. */
const SHOW_AFTER_MS = 150;
/** The wait before "Still loading" and the retry button are added, in milliseconds. */
const SLOW_AFTER_MS = 8000;

/** The shapes the placeholder can take. */
export const SHAPES = ["train", "rows", "tiles", "stage", "cards", "map"];

/**
 * Give the shape of the placeholder of Data: the tiles of the images, or a map with its side column on the Map tab.
 * @param {string|undefined} tab - the tab the address names (`?tab=`), if any.
 * @returns {string} one of `SHAPES`.
 */
export function dataShape(tab) {
  return tab === "map" ? "map" : "tiles";
}

/**
 * Make one grey bar.
 * @param {string} name - the class of its size, for example "skeleton-card".
 * @returns {HTMLElement} the bar, hidden from screen readers.
 */
function bar(name) {
  return el("span", { class: `skeleton ${name}`, "aria-hidden": "true" });
}

/**
 * Make several bars of one size.
 * @param {string} name - the class of their size.
 * @param {number} count - how many.
 * @returns {HTMLElement[]} the bars.
 */
function bars(name, count) {
  return Array.from({ length: count }, () => bar(name));
}

/**
 * Make the tab blocks that Train, Runs and Versions share.
 * @returns {HTMLElement} the three tab blocks.
 */
function tabBlocks() {
  return el("div", { class: "skeleton-tabs" }, ...bars("skeleton-tab", 3));
}

/**
 * Make the body of a shape.
 * @param {string} shape - one of `SHAPES`.
 * @returns {Array<HTMLElement>} the blocks of the shape.
 */
function shapeBody(shape) {
  if (shape === "rows") {
    return [tabBlocks(), el("div", { class: "skeleton-rows" }, ...bars("skeleton-row", 6))];
  }
  if (shape === "tiles") {
    return [el("div", { class: "skeleton-toolbar" }, bar("skeleton-button"), bar("skeleton-button"), bar("skeleton-button")), el("div", { class: "skeleton-tiles" }, ...bars("skeleton-tile", 12))];
  }
  if (shape === "map") {
    const toolbar = el("div", { class: "skeleton-toolbar" }, bar("skeleton-button"), bar("skeleton-button"), bar("skeleton-button"));
    return [el("div", { class: "skeleton-layout" }, el("div", { class: "skeleton-picker" }, toolbar, bar("skeleton-map")), el("div", { class: "skeleton-side" }, ...bars("skeleton-line", 5)))];
  }
  if (shape === "stage") {
    return [el("div", { class: "skeleton-layout" }, bar("skeleton-stage"), el("div", { class: "skeleton-side" }, ...bars("skeleton-line", 3), bar("skeleton-button")))];
  }
  if (shape === "cards") {
    return [bar("skeleton-line"), bar("skeleton-block"), bar("skeleton-line"), bar("skeleton-block")];
  }
  return [tabBlocks(), el("div", { class: "skeleton-layout" }, el("div", { class: "skeleton-picker" }, bar("skeleton-line"), ...bars("skeleton-card", 3)), el("div", { class: "skeleton-side" }, ...bars("skeleton-line", 3), bar("skeleton-button")))];
}

/**
 * Make the placeholder of a shape.
 * @param {string} shape - one of `SHAPES`.
 * @returns {HTMLElement} the placeholder; its status is read once as "Loading".
 */
function loadingSkeleton(shape) {
  return el("div", { class: "models-skeleton", role: "status" }, el("p", { class: "muted skeleton-label", text: t("ui.loading") }), ...shapeBody(shape));
}

/**
 * Put the placeholder in its host, unless the host is hidden by then (the page finished or failed).
 * @param {HTMLElement} host - the element that holds the placeholder.
 * @param {HTMLElement} skeleton - the placeholder.
 */
function showSkeleton(host, skeleton) {
  if (!host.hidden) {
    host.replaceChildren(skeleton);
  }
}

/**
 * Show the placeholder in a host after 150 ms, and "Still loading... Try again" after 8 s, until it is stopped. The
 * host is `aria-busy` meanwhile. Nothing is drawn when the host is hidden by then (the page finished or failed).
 * @param {HTMLElement} host - the element that will hold the placeholder.
 * @param {string} shape - one of `SHAPES`.
 * @param {Function} retry - called when the person chooses "Try again".
 * @param {number} [delay=SHOW_AFTER_MS] - the wait before the placeholder is drawn; a page that has just replaced the
 *   one before it passes 0, because an empty page with only its title is worse than a short flash of the shape.
 * @returns {Function} stops the timers, removes the placeholder and `aria-busy`; safe to call again.
 */
export function startLoading(host, shape, retry, delay = SHOW_AFTER_MS) {
  const skeleton = loadingSkeleton(shape);
  host.setAttribute("aria-busy", "true");
  const showTimer = delay > 0 ? setTimeout(() => showSkeleton(host, skeleton), delay) : null;
  if (delay <= 0) {
    showSkeleton(host, skeleton);
  }
  const slowTimer = setTimeout(() => {
    if (!host.hidden) {
      skeleton.append(el("p", { class: "skeleton-slow muted" }, el("span", { text: t("ui.loading.slow") }), " ", el("button", { type: "button", class: "btn btn-ghost btn-sm", text: t("ui.retry"), onclick: retry })));
    }
  }, SLOW_AFTER_MS);
  return () => {
    clearTimeout(showTimer);
    clearTimeout(slowTimer);
    skeleton.remove();
    host.removeAttribute("aria-busy");
  };
}
