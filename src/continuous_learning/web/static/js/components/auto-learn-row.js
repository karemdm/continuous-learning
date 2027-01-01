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
import { Debounce } from "../shell/debounce.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { createPopover } from "./popover.js";

const MIN = 5;
const MAX = 1000;
const DEFAULT_EVERY = 20;  // shown until the server sends the stored setting (same as `DEFAULT_EVERY` of `ml/learning/auto_learn.py`)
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
function parseEvery(text) {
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
function imageKey(key, images) {
  return (images && IMAGE_KEYS[key]) || key;
}

/**
 * Build the state of the row: the options, what the server sent and the elements.
 * @param {Object} options - how it works (see `createAutoLearnRow`).
 * @returns {Object} the state.
 */
function createState(options) {
  const id = `auto-${Math.random().toString(36).slice(2, 8)}`;
  // editing: true from the first change until its save ended, so the server does not overwrite the draft
  const s = { images: false, normal: false, ...options, auto: null, announced: "", editing: false };
  s.later = new Debounce(() => save(s), DELAY);
  s.title = el("span", { class: "auto-title", id: `${id}-title` });
  s.help = el("div", { class: "auto-help", id: `${id}-help`, role: "dialog", hidden: true });
  s.tip = el("button", { type: "button", class: "auto-info", "aria-haspopup": "dialog", "aria-controls": s.help.id }, icon("info"));
  s.tipBox = el("span", { class: "auto-info-box" }, s.tip, s.help);
  s.toggle = el("button", { type: "button", class: "auto-switch", role: "switch", "aria-checked": "false", "aria-labelledby": `${id}-title`, onclick: () => flip(s) }, el("span", { class: "auto-track", "aria-hidden": "true" }));
  s.fieldLabel = el("label", { class: "auto-field-label", for: `${id}-every` });
  s.input = el("input", { id: `${id}-every`, class: "input auto-every", type: "number", inputmode: "numeric", min: MIN, max: MAX, step: "1", autocomplete: "off", "aria-describedby": `${id}-error` });
  s.less = el("button", { type: "button", class: "btn btn-secondary auto-step", onclick: () => step(s, -1) }, icon("minus"));
  s.more = el("button", { type: "button", class: "btn btn-secondary auto-step", onclick: () => step(s, 1) }, icon("plus"));
  s.error = el("p", { class: "field-error auto-error", id: `${id}-error` });
  s.status = el("span", { class: "auto-status muted", role: "status" });
  s.stateIcon = el("span", { class: "auto-state-icon" });
  s.stateWords = el("span", { class: "auto-state-text" });
  s.action = el("button", { type: "button", class: "btn btn-secondary btn-sm auto-action", hidden: true });
  s.state = el("div", { class: "auto-state" }, s.stateIcon, s.stateWords, s.action);
  s.live = el("p", { class: "sr-only", "aria-live": "polite" });
  s.controls = el("div", { class: "auto-controls" }, s.fieldLabel, el("div", { class: "auto-stepper" }, s.input, s.less, s.more));
  s.element = el(
    "section",
    { class: "auto-row", "aria-label": t("ui.learn.auto.title"), hidden: true },
    el("div", { class: "auto-head" }, el("span", { class: "auto-name" }, s.title, s.tipBox), s.toggle),
    s.controls,
    s.error,
    s.state,
    s.status,
    s.live,
  );
  return s;
}

/**
 * Draw the texts of the row and of its state.
 * @param {Object} s - the state of the row.
 */
function paint(s) {
  const title = t(s.auto?.first ? "ui.learn.auto.title_first" : "ui.learn.auto.title");  // before any learning there is nothing to learn "again"
  s.title.textContent = title;
  s.help.textContent = t(imageKey("ui.learn.auto.help", s.images), { n: shownEvery(s) });
  s.help.setAttribute("aria-label", title);
  s.tip.setAttribute("aria-label", t("ui.learn.auto.info"));
  s.fieldLabel.textContent = t(imageKey("ui.learn.auto.field", s.images));
  s.less.setAttribute("aria-label", t(imageKey("ui.learn.auto.less", s.images)));
  s.more.setAttribute("aria-label", t(imageKey("ui.learn.auto.more", s.images)));
  s.element.setAttribute("aria-label", title);
  if (!s.auto) {
    return;
  }
  const enabled = s.toggle.getAttribute("aria-checked") === "true";
  s.controls.hidden = !enabled;  // the number has no meaning while the setting is off
  const kind = KINDS[s.auto.state] ?? KINDS.counting;
  s.state.className = `auto-state is-${kind.tone}`;
  s.stateIcon.replaceChildren(...(kind.icon ? [icon(kind.icon)] : []));
  const words = stateText(s.auto, s.images, s.normal);
  s.stateWords.textContent = words;
  paintAction(s);
  if (s.announced !== s.auto.state) {
    if (s.announced !== "") {
      s.live.textContent = words;
    }
    s.announced = s.auto.state;
  }
}

/**
 * Show the button of a paused state (Open Versions, Embed now, Learn again once), if the state has one.
 * @param {Object} s - the state of the row.
 */
function paintAction(s) {
  const keys = { pinned: "ui.learn.auto.action.versions", not_embedded: "ui.learn.auto.action.embed", no_weights: "ui.learn.auto.action.once" };
  const { auto } = s;
  const key = auto ? keys[auto.state] : undefined;
  s.action.hidden = !key;
  s.action.textContent = key ? t(key) : "";
  s.action.onclick = auto?.state === "pinned" ? () => s.onOpenVersions(auto.current) : () => s.onLearnOnce();
}

/**
 * Give the number the help sentence names: the one typed when it is valid, else the saved one.
 * @param {Object} s - the state of the row.
 * @returns {number} the number of new examples.
 */
function shownEvery(s) {
  return parseEvery(s.input.value) ?? s.auto?.every ?? DEFAULT_EVERY;
}

/**
 * Read the number in the field, or show why it cannot be used.
 * @param {Object} s - the state of the row.
 * @returns {number|null} the number, or null when the field holds something else.
 */
function validEvery(s) {
  const value = parseEvery(s.input.value);
  s.error.textContent = value === null ? t("ui.learn.auto.error") : "";
  s.input.setAttribute("aria-invalid", value === null ? "true" : "false");
  return value;
}

/**
 * Turn the setting on or off.
 * @param {Object} s - the state of the row.
 */
function flip(s) {
  s.toggle.setAttribute("aria-checked", s.toggle.getAttribute("aria-checked") === "true" ? "false" : "true");
  changed(s);
}

/**
 * Move the number by a step and save it.
 * @param {Object} s - the state of the row.
 * @param {number} by - how much to add (negative to take away).
 */
function step(s, by) {
  const now = parseEvery(s.input.value) ?? s.auto?.every ?? DEFAULT_EVERY;
  s.input.value = String(Math.min(MAX, Math.max(MIN, now + by)));
  changed(s);
}

/**
 * Note that the person is typing: the number is checked but not saved, so a slip on the way to the number meant
 * (10 on the way to 100) never starts a learning. It is saved when the field is left or Enter is pressed.
 * @param {Object} s - the state of the row.
 */
function typing(s) {
  s.editing = true;
  s.later.cancel();
  s.status.textContent = "";
  paint(s);
  validEvery(s);
}

/**
 * Note a change of the person and save it after the pause (or at once with `now`).
 * @param {Object} s - the state of the row.
 * @param {boolean} [now] - save without waiting (Enter).
 */
function changed(s, now = false) {
  s.editing = true;
  s.later.cancel();
  s.status.textContent = "";
  paint(s);
  if (validEvery(s) === null) {
    return;
  }
  if (now) {
    save(s);
  } else {
    s.later.run();
  }
}

/**
 * Empty the status line if it still says Saved.
 * @param {Object} s - the state of the row.
 */
function clearSaved(s) {
  if (s.status.textContent === t("ui.learn.auto.saved")) {
    s.status.textContent = "";
  }
}

/**
 * Save the switch and the number; keep what is on screen when the save fails and offer to try again.
 * @param {Object} s - the state of the row.
 * @returns {Promise<void>} resolves when the answer came.
 */
async function save(s) {
  const every = validEvery(s);
  if (every === null || s.signal.aborted) {
    return;
  }
  const enabled = s.toggle.getAttribute("aria-checked") === "true";
  try {
    await api(`${s.base}/auto-learn`, { method: "PUT", body: { enabled, every }, quiet: true });
  } catch (failure) {
    if (!s.signal.aborted) {
      s.status.replaceChildren(el("span", { text: t("ui.learn.auto.not_saved") }), " ", el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.retry"), onclick: () => save(s) }));
      if (!(failure instanceof ApiError)) {
        s.status.title = errorText(failure);
      }
    }
    return;
  }
  s.editing = false;
  s.status.textContent = t("ui.learn.auto.saved");
  window.setTimeout(() => clearSaved(s), 2500);
  s.onSaved();
}

/**
 * Move the focus into the explanation once it opened.
 * @param {Object} s - the state of the row.
 */
function focusHelp(s) {
  if (!s.help.hidden) {
    s.help.focus();
  }
}

/**
 * Keep the Escape that closes the explanation from also closing the popover of Label around it.
 * @param {Object} s - the state of the row.
 * @param {KeyboardEvent} event - the key.
 */
function keepEscape(s, event) {
  if (event.key === "Escape" && !s.help.hidden) {
    event.stopPropagation();
  }
}

/**
 * Put back the switch and the number the server has, dropping the draft (Escape in the field).
 * @param {Object} s - the state of the row.
 */
function revert(s) {
  s.later.cancel();
  s.editing = false;
  s.input.value = String(s.auto?.every ?? DEFAULT_EVERY);
  s.toggle.setAttribute("aria-checked", s.auto?.enabled ? "true" : "false");
  validEvery(s);
  paint(s);
}

/**
 * Handle the keys of the field: PageUp and PageDown step by 10, Enter saves at once, Escape goes back.
 * @param {Object} s - the state of the row.
 * @param {KeyboardEvent} event - the key.
 */
function onFieldKey(s, event) {
  if (event.key === "PageUp" || event.key === "PageDown") {
    event.preventDefault();
    step(s, event.key === "PageUp" ? BIG_STEP : -BIG_STEP);
  } else if (event.key === "Enter") {
    event.preventDefault();
    changed(s, true);
  } else if (event.key === "Escape") {
    event.preventDefault();
    revert(s);
  }
}

/**
 * Draw the `auto` block of the state of the type.
 * @param {Object} s - the state of the row.
 * @param {Object|null} next - the block, or null for a type that never learns on its own (the row is hidden).
 */
function update(s, next) {
  s.auto = next;
  s.element.hidden = !next;
  if (!next) {
    return;
  }
  if (!s.editing) {
    s.toggle.setAttribute("aria-checked", next.enabled ? "true" : "false");
    if (document.activeElement !== s.input) {
      s.input.value = String(next.every);
    }
    validEvery(s);
  }
  paint(s);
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
export function createAutoLearnRow(options) {
  const s = createState(options);
  createPopover({ wrapper: s.tipBox, button: s.tip, panel: s.help });
  s.tip.addEventListener("click", () => focusHelp(s));
  s.tipBox.addEventListener("keydown", (event) => keepEscape(s, event));
  s.help.tabIndex = -1;
  s.input.addEventListener("input", () => typing(s));
  s.input.addEventListener("change", () => changed(s));
  s.input.addEventListener("keydown", (event) => onFieldKey(s, event));
  return { element: s.element, update: (next) => update(s, next), refreshTexts: () => paint(s) };
}
