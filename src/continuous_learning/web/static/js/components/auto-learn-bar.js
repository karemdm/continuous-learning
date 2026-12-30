/**
 * The line "Learn again on its own: Off · Set up" in the header of Label: one 32 px button (the setting and its state
 * in words) that opens a popover (a bottom sheet under 768 px) holding the model line and the row of the setting
 * (`auto-learn-row`: the switch, the number of new examples and what it is doing). It is not part of the page flow,
 * so the image keeps the room; the setting itself is the same component Models > Train uses.
 * @module components/auto-learn-bar
 */

import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { createPopover } from "./popover.js";

/** The states in which the setting needs the person (the line shows a warning sign). */
const ATTENTION = new Set(["pinned", "not_embedded", "no_weights", "error"]);
/** The states in which a learning is waiting or running. */
const WORKING = new Set(["queued", "running"]);

/**
 * Say in one word what the setting is doing.
 * @param {Object|null} auto - the `auto` block of the state (`enabled`, `state`), or null.
 * @returns {{key: string, attention: boolean}} the key of the word (`ui.learn.auto.bar.*`) and whether it needs the person.
 */
export function barState(auto) {
  if (!auto || !auto.enabled) {
    return { key: "ui.learn.auto.bar.off", attention: false };
  }
  if (ATTENTION.has(auto.state)) {
    return { key: "ui.learn.auto.bar.attention", attention: true };
  }
  return { key: WORKING.has(auto.state) ? "ui.learn.auto.bar.working" : "ui.learn.auto.bar.on", attention: false };
}

/**
 * Keep the panel inside the window: it opens towards the right from the button, and moves left when the bar sits
 * near the right edge (the header wraps at some widths) so that its switch can be reached. A bottom sheet needs nothing.
 * @param {{panel: HTMLElement, element: HTMLElement}} s - the panel and the bar.
 */
function fitPanel(s) {
  const { panel, element } = s;
  panel.style.insetInlineStart = "";
  if (getComputedStyle(panel).position === "fixed") {
    return;
  }
  panel.hidden = false;  // it has no size while hidden
  const margin = 16;
  const left = element.getBoundingClientRect().left;
  const shift = Math.min(0, window.innerWidth - margin - panel.offsetWidth - left);
  panel.style.insetInlineStart = `${Math.max(margin - left, shift)}px`;
}

/**
 * Draw the words of the button.
 * @param {{auto: Object|null, label: HTMLElement, state: HTMLElement, set: HTMLElement, button: HTMLElement, panel: HTMLElement}} s -
 *   the state of the bar and its parts (the button says in its tooltip what the setting does).
 */
function paintBar(s) {
  const shown = barState(s.auto);
  s.label.textContent = t(s.auto?.first ? "ui.learn.auto.bar.label_first" : "ui.learn.auto.bar.label");
  s.state.replaceChildren(...(shown.attention ? [el("span", { class: "auto-bar-warn", "aria-hidden": "true" }, icon("warning"))] : []), el("span", { text: t(shown.key) }));
  s.state.classList.toggle("is-attention", shown.attention);
  s.set.textContent = t("ui.learn.auto.bar.set_up");
  s.button.title = t("ui.learn.auto.bar.hint");
  s.panel.setAttribute("aria-label", t(s.auto?.first ? "ui.learn.auto.title_first" : "ui.learn.auto.title"));
}

/**
 * Create the bar.
 * @param {Object} options - how it works.
 * @param {HTMLElement[]} options.content - what the popover holds (the row of the setting, and the model line).
 * @returns {{element: HTMLElement, update: Function, refreshTexts: Function, close: Function}} the bar (it keeps its
 *   room but is not seen until the first `update`, so the header does not move when the state arrives), `update(auto)`
 *   (draw the state; null hides the bar), `refreshTexts()` (after a change of language) and `close()` (close the popover).
 */
export function createAutoLearnBar({ content }) {
  const panelId = `auto-pop-${Math.random().toString(36).slice(2, 8)}`;
  const label = el("span", { class: "auto-bar-label" });
  const state = el("span", { class: "auto-bar-state" });
  const set = el("span", { class: "auto-bar-set" });
  const button = el("button", { type: "button", class: "btn btn-ghost auto-bar-button", "aria-haspopup": "dialog", "aria-controls": panelId }, label, state, el("span", { class: "auto-bar-dot", "aria-hidden": "true", text: "·" }), set);
  const panel = el("div", { class: "auto-pop", id: panelId, role: "dialog", hidden: true }, ...content);
  const element = el("div", { class: "auto-bar is-pending" }, button, panel);
  const s = { auto: null, label, state, set, button, panel, element };
  const popover = createPopover({ wrapper: element, button, panel, onOpen: () => fitPanel(s) });

  paintBar(s);
  return {
    element,
    update(next) {
      s.auto = next;
      element.classList.remove("is-pending");
      element.hidden = !next;
      if (!next) {
        popover.close(false);
      }
      paintBar(s);
    },
    refreshTexts: () => paintBar(s),
    close: () => popover.close(false),
  };
}
