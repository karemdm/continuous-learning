/**
 * The block "Learn again on its own", the one component of Label (inside the popover of the header) and Models > Train
 * (in the card "This run"), drawn the same in both: a box with the title (13/20, weight 500, an info popover that
 * explains it) and the switch at its right, the number of new examples that starts a learning (96 px field with a
 * stepper, hidden while the setting is off) and one 12/16 line that says what the setting is doing and why nothing is
 * happening.
 *
 * The setting is saved by `PUT .../auto-learn` 400 ms after the last change of the switch or a step, and when the person
 * leaves the number or presses Enter (never while typing: 10 on the way to 100 must not start a learning); the state line comes from the `auto`
 * block of `GET .../models` (the panel reads it, so there is no polling of its own) and always has words next to its
 * icon. The count updates silently on each label; only a change of state is announced, once. Nothing here writes a
 * label: the server learns again, and the new version is announced by the screen as any other.
 * @module components/auto-learn-row
 */

import { ApiError, api, codeText, errorText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { createPopover } from "./popover.js";

const MIN = 5;
const MAX = 1000;
const DEFAULT_EVERY = 20;  // shown until the server sends the stored setting (same as `DEFAULT_EVERY` of `ml/auto_learn.py`)
const DELAY = 400;  // ms between the last change and the save
const BIG_STEP = 10;
const IMAGE_KEYS = {
  "ui.learn.auto.help": "ui.learn.auto.help_images",
  "ui.learn.auto.field": "ui.learn.auto.field_images",
  "ui.learn.auto.less": "ui.learn.auto.less_images",
  "ui.learn.auto.more": "ui.learn.auto.more_images",
  "ui.learn.auto.state.counting": "ui.learn.auto.state.counting_images",
  "ui.learn.auto.state.due": "ui.learn.auto.state.due_images",
  "ui.learn.auto.state.below_min": "ui.learn.auto.state.below_min_images",
  "ui.learn.auto.state.no_version": "ui.learn.auto.state.no_version_images",
  "ui.learn.auto.state.error": "ui.learn.auto.state.error_images",
};
// the anomaly type: below its minimum it waits for images labelled Normal (no threshold, so no suggestion)
const NORMAL_KEYS = {
  "ui.learn.auto.state.below_min": "ui.learn.auto.state.below_min_normal",
};
const STATE_TEXTS = {
  off: "ui.learn.auto.state.off",
  counting: "ui.learn.auto.state.counting",
  below_min: "ui.learn.auto.state.below_min",
  no_version: "ui.learn.auto.state.no_version",
  queued: "ui.learn.auto.state.queued",
  running: "ui.learn.auto.state.running",
  pinned: "ui.learn.auto.state.pinned",
  not_embedded: "ui.learn.auto.state.not_embedded",
  no_weights: "ui.learn.auto.state.no_weights",
  error: "ui.learn.auto.state.error",
};
const KINDS = {
  off: { icon: null, tone: "off" },
  counting: { icon: "info", tone: "info" },
  below_min: { icon: "info", tone: "info" },
  no_version: { icon: "info", tone: "info" },
  queued: { icon: "info", tone: "info" },
  running: { icon: "info", tone: "info" },
  pinned: { icon: "warning", tone: "warn" },
  not_embedded: { icon: "warning", tone: "warn" },
  no_weights: { icon: "warning", tone: "warn" },
  error: { icon: "warning", tone: "danger" },
};

/**
 * Check what the person typed.
 * @param {string} text - the value of the field.
 * @returns {number|null} the whole number from 5 to 1000, or null when it is not one.
 */
export function parseEvery(text) {
  const value = Number(text);
  return text.trim() !== "" && Number.isInteger(value) && value >= MIN && value <= MAX ? value : null;
}

/**
 * Write the state line of the setting.
 * @param {Object} auto - the `auto` block: `{enabled, every, state, count, since, support, missing, current, next, reason}`.
 * @param {boolean} [images] - a type of boxes (its examples are complete images).
 * @param {boolean} [normal] - the anomaly type (its minimum is images labelled Normal).
 * @returns {string} the sentence, for example "On. 12 of 20 new examples since m3."
 */
export function stateText(auto, images = false, normal = false) {
  const due = auto.state === "counting" && auto.count >= auto.every;
  const plain = due ? "ui.learn.auto.state.due" : (STATE_TEXTS[auto.state] ?? STATE_TEXTS.counting);
  const key = (normal && NORMAL_KEYS[plain]) || imageKey(plain, images);
  if (auto.state === "below_min") {
    return t(key, { count: auto.support });
  }
  if (auto.state === "not_embedded") {
    return t(key, { count: auto.missing });
  }
  if (auto.state === "error") {
    return t(key, { reason: codeText(auto.reason ?? "unknown", {}), n: auto.every });
  }
  return t(key, { count: auto.count, n: auto.every, model: auto.since ?? "", current: auto.current ?? "", next: auto.next ?? "" });
}

/**
 * Give the text of a type of boxes when it has its own: there an example is a complete image (Complete or No object).
 * @param {string} key - the text of a type of classes.
 * @param {boolean} images - true for a type of boxes.
 * @returns {string} the key to use.
 */
export function imageKey(key, images) {
  return (images && IMAGE_KEYS[key]) || key;
}

/**
 * Create the row.
 * @param {Object} options - how it works.
 * @param {string} options.base - the path of the type, `/api/projects/{id}/types/{type}`.
 * @param {AbortSignal} options.signal - aborted when the person leaves the page.
 * @param {Function} options.onSaved - called after the setting was saved (the panel reads the state again).
 * @param {Function} options.onOpenVersions - called by Open Versions of the paused state.
 * @param {Function} options.onLearnOnce - called by Embed now and Learn again once (the manual path asks for the consent).
 * @param {boolean} [options.images] - a type of boxes: the examples counted are complete images.
 * @param {boolean} [options.normal] - the anomaly type: its minimum is images labelled Normal.
 * @returns {{element: HTMLElement, update: Function, refreshTexts: Function}} the row, `update(auto)` (draw the `auto`
 *   block of the state; null hides the row) and `refreshTexts()` (draw it again after the language changed).
 */
export function createAutoLearnRow({ base, signal, onSaved, onOpenVersions, onLearnOnce, images = false, normal = false }) {
  let auto = null;
  let timer = null;
  let announced = "";
  let editing = false;  // true from the first change until its save ended: the server does not overwrite the draft
  const id = `auto-${Math.random().toString(36).slice(2, 8)}`;

  const title = el("span", { class: "auto-title", id: `${id}-title` });
  const help = el("div", { class: "auto-help", id: `${id}-help`, role: "dialog", hidden: true });
  const tip = el("button", { type: "button", class: "auto-info", "aria-haspopup": "dialog", "aria-controls": help.id }, icon("info"));
  const tipBox = el("span", { class: "auto-info-box" }, tip, help);
  const toggle = el("button", { type: "button", class: "auto-switch", role: "switch", "aria-checked": "false", "aria-labelledby": `${id}-title`, onclick: () => flip() }, el("span", { class: "auto-track", "aria-hidden": "true" }));
  const fieldLabel = el("label", { class: "auto-field-label", for: `${id}-every` });
  const input = el("input", { id: `${id}-every`, class: "input auto-every", type: "number", inputmode: "numeric", min: MIN, max: MAX, step: "1", autocomplete: "off", "aria-describedby": `${id}-error` });
  const less = el("button", { type: "button", class: "btn btn-secondary auto-step", onclick: () => step(-1) }, icon("minus"));
  const more = el("button", { type: "button", class: "btn btn-secondary auto-step", onclick: () => step(1) }, icon("plus"));
  const error = el("p", { class: "field-error auto-error", id: `${id}-error` });
  const status = el("span", { class: "auto-status muted", role: "status" });
  const stateIcon = el("span", { class: "auto-state-icon" });
  const stateWords = el("span", { class: "auto-state-text" });
  const action = el("button", { type: "button", class: "btn btn-secondary btn-sm auto-action", hidden: true });
  const state = el("div", { class: "auto-state" }, stateIcon, stateWords, action);
  const live = el("p", { class: "sr-only", "aria-live": "polite" });
  const controls = el("div", { class: "auto-controls" }, fieldLabel, el("div", { class: "auto-stepper" }, input, less, more));
  const element = el(
    "section",
    { class: "auto-row", "aria-label": t("ui.learn.auto.title"), hidden: true },
    el("div", { class: "auto-head" }, el("span", { class: "auto-name" }, title, tipBox), toggle),
    controls,
    error,
    state,
    status,
    live,
  );

  /**
   * Draw the texts of the row and of its state.
   */
  function paint() {
    title.textContent = t("ui.learn.auto.title");
    help.textContent = t(imageKey("ui.learn.auto.help", images), { n: shownEvery() });
    help.setAttribute("aria-label", t("ui.learn.auto.title"));
    tip.setAttribute("aria-label", t("ui.learn.auto.info"));
    fieldLabel.textContent = t(imageKey("ui.learn.auto.field", images));
    less.setAttribute("aria-label", t(imageKey("ui.learn.auto.less", images)));
    more.setAttribute("aria-label", t(imageKey("ui.learn.auto.more", images)));
    element.setAttribute("aria-label", t("ui.learn.auto.title"));
    if (!auto) {
      return;
    }
    const enabled = toggle.getAttribute("aria-checked") === "true";
    controls.hidden = !enabled;  // the number has no meaning while the setting is off
    const kind = KINDS[auto.state] ?? KINDS.counting;
    state.className = `auto-state is-${kind.tone}`;
    stateIcon.replaceChildren(...(kind.icon ? [icon(kind.icon)] : []));
    const words = stateText(auto, images, normal);
    stateWords.textContent = words;
    paintAction();
    if (announced !== auto.state) {
      if (announced !== "") {
        live.textContent = words;
      }
      announced = auto.state;
    }
  }

  /**
   * Show the button of a paused state (Open Versions, Embed now, Learn again once), if the state has one.
   */
  function paintAction() {
    const keys = { pinned: "ui.learn.auto.action.versions", not_embedded: "ui.learn.auto.action.embed", no_weights: "ui.learn.auto.action.once" };
    const key = auto ? keys[auto.state] : undefined;
    action.hidden = !key;
    action.textContent = key ? t(key) : "";
    action.onclick = auto?.state === "pinned" ? () => onOpenVersions(auto.current) : () => onLearnOnce();
  }

  /**
   * Give the number the help sentence names: the one typed when it is valid, else the saved one.
   * @returns {number} the number of new examples.
   */
  function shownEvery() {
    return parseEvery(input.value) ?? auto?.every ?? DEFAULT_EVERY;
  }

  /**
   * Read the number in the field, or show why it cannot be used.
   * @returns {number|null} the number, or null when the field holds something else.
   */
  function validEvery() {
    const value = parseEvery(input.value);
    error.textContent = value === null ? t("ui.learn.auto.error") : "";
    input.setAttribute("aria-invalid", value === null ? "true" : "false");
    return value;
  }

  /**
   * Turn the setting on or off.
   */
  function flip() {
    toggle.setAttribute("aria-checked", toggle.getAttribute("aria-checked") === "true" ? "false" : "true");
    changed();
  }

  /**
   * Move the number by a step and save it.
   * @param {number} by - how much to add (negative to take away).
   */
  function step(by) {
    const now = parseEvery(input.value) ?? auto?.every ?? DEFAULT_EVERY;
    input.value = String(Math.min(MAX, Math.max(MIN, now + by)));
    changed();
  }

  /**
   * Note that the person is typing: the number is checked but not saved, so a slip on the way to the number meant
   * (10 on the way to 100) never starts a learning. It is saved when the field is left or Enter is pressed.
   */
  function typing() {
    editing = true;
    window.clearTimeout(timer);
    status.textContent = "";
    paint();
    validEvery();
  }

  /**
   * Note a change of the person and save it after the pause (or at once with `now`).
   * @param {boolean} [now] - save without waiting (Enter).
   */
  function changed(now = false) {
    editing = true;
    window.clearTimeout(timer);
    status.textContent = "";
    paint();
    if (validEvery() === null) {
      return;
    }
    timer = window.setTimeout(save, now ? 0 : DELAY);
  }

  /**
   * Save the switch and the number; keep what is on screen when the save fails and offer to try again.
   * @returns {Promise<void>} resolves when the answer came.
   */
  async function save() {
    const every = validEvery();
    if (every === null || signal.aborted) {
      return;
    }
    const enabled = toggle.getAttribute("aria-checked") === "true";
    try {
      await api(`${base}/auto-learn`, { method: "PUT", body: { enabled, every }, quiet: true });
    } catch (failure) {
      if (!signal.aborted) {
        status.replaceChildren(el("span", { text: t("ui.learn.auto.not_saved") }), " ", el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.learn.auto.try_again"), onclick: () => save() }));
        if (!(failure instanceof ApiError)) {
          status.title = errorText(failure);
        }
      }
      return;
    }
    editing = false;
    status.textContent = t("ui.learn.auto.saved");
    window.setTimeout(() => {
      if (status.textContent === t("ui.learn.auto.saved")) {
        status.textContent = "";
      }
    }, 2500);
    onSaved();
  }

  createPopover({ wrapper: tipBox, button: tip, panel: help });
  tip.addEventListener("click", () => {
    if (!help.hidden) {
      help.focus();
    }
  });
  tipBox.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !help.hidden) {
      event.stopPropagation();  // the Escape that closes the explanation does not also close the popover of Label around it
    }
  });
  help.tabIndex = -1;
  input.addEventListener("input", () => typing());
  input.addEventListener("change", () => changed());
  input.addEventListener("keydown", (event) => {
    if (event.key === "PageUp" || event.key === "PageDown") {
      event.preventDefault();
      step(event.key === "PageUp" ? BIG_STEP : -BIG_STEP);
    } else if (event.key === "Enter") {
      event.preventDefault();
      changed(true);
    } else if (event.key === "Escape") {
      event.preventDefault();
      window.clearTimeout(timer);
      editing = false;
      input.value = String(auto?.every ?? DEFAULT_EVERY);
      toggle.setAttribute("aria-checked", auto?.enabled ? "true" : "false");
      validEvery();
      paint();
    }
  });

  return {
    element,
    /**
     * Draw the `auto` block of the state of the type.
     * @param {Object|null} next - the block, or null for a type that never learns on its own (the row is hidden).
     */
    update(next) {
      auto = next;
      element.hidden = !next;
      if (!next) {
        return;
      }
      if (!editing) {
        toggle.setAttribute("aria-checked", next.enabled ? "true" : "false");
        if (document.activeElement !== input) {
          input.value = String(next.every);
        }
        validEvery();
      }
      paint();
    },
    refreshTexts: paint,
  };
}
