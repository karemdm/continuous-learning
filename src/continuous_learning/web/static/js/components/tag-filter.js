/**
 * The tag filter: one compact button ("Tags", with how many are chosen) that opens a panel with the tags of the
 * project (each with how many images have it), "Any of them" or "All of them", and Clear. It composes with the
 * other filters of the list; `tagQuery` gives the query parameters of the image list (`tag`, `tag_mode`).
 * @module components/tag-filter
 */

import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { listTags, sameTag } from "./image-tags.js";
import { createPopover } from "./popover.js";

/** No tag chosen. */
export const NO_TAGS = Object.freeze({ names: [], mode: "any" });

let filters = 0;

/**
 * Give the query parameters of an image list for the tags chosen.
 * @param {{names: string[], mode: string}} chosen - the tags and `any` or `all`.
 * @returns {Object<string, string|string[]>} `tag` (the list of names) and, with more than one, `tag_mode`; empty with
 *   no tag.
 */
export function tagQuery(chosen) {
  if (chosen.names.length === 0) {
    return {};
  }
  return chosen.names.length > 1 ? { tag: [...chosen.names], tag_mode: chosen.mode } : { tag: [...chosen.names] };
}

/**
 * Follow a renamed tag in a choice, so a filter by the old name keeps its images under the new one.
 * @param {{names: string[], mode: string}} chosen - the tags and `any` or `all`.
 * @param {{kind: string, name: string, to?: string}} change - a change of tags (only `rename` touches the choice).
 * @returns {{names: string[], mode: string}} the choice with the new name, or `chosen` itself when the change does
 *   not touch it (a tag renamed into one already chosen counts once).
 */
export function renameChosen(chosen, change) {
  if (change.kind !== "rename" || !chosen.names.some((name) => sameTag(name, change.name))) {
    return chosen;
  }
  const names = [];
  for (const name of chosen.names) {
    const next = sameTag(name, change.name) ? change.to : name;
    if (!names.some((kept) => sameTag(kept, next))) {
      names.push(next);
    }
  }
  return { names, mode: chosen.mode };
}

/**
 * Create the filter.
 * @param {Object} options - how it works.
 * @param {string} options.projectId - the project.
 * @param {Function} options.onChange - called with `{names, mode}` when the choice changes.
 * @returns {{element: HTMLElement, set: Function, state: Function, reload: Function}} the filter, `set(chosen)`
 *   (show a choice without calling `onChange`), `state()` and `reload()` (read the tags again while it is open).
 */
export function createTagFilter({ projectId, onChange }) {
  filters += 1;
  const panelId = `tag-filter-${filters}`;
  const s = { projectId, onChange, chosen: NO_TAGS, tags: [] };
  s.label = el("span", { class: "tag-filter-label" });
  s.button = el("button", { type: "button", class: "chip tag-filter-button", title: t("ui.tags.tooltip"), "data-i18n-title": "ui.tags.tooltip", "aria-expanded": "false", "aria-controls": panelId, "aria-haspopup": "dialog" }, icon("tag"), s.label);
  s.panel = el("div", { class: "popover-panel tag-filter-panel", id: panelId, role: "dialog", "aria-label": t("ui.tags.filter"), hidden: true });
  s.panel.addEventListener("change", () => readChoice(s));
  const element = el("div", { class: "popover tag-filter" }, s.button, s.panel);
  createPopover({ wrapper: element, button: s.button, panel: s.panel, onOpen: () => reload(s) });
  paintButton(s);
  return {
    element,
    set: (chosen) => set(s, chosen),
    state: () => s.chosen,
    reload: () => (s.panel.hidden ? Promise.resolve() : reload(s)),
  };
}

/**
 * Show a choice.
 * @param {Object} s - the state of the filter.
 * @param {{names: string[], mode: string}} chosen - the tags and `any` or `all`.
 * @param {boolean} [repaint=true] - draw the panel again (false when the panel made the choice: its boxes keep
 *   the focus).
 */
function set(s, chosen, repaint = true) {
  s.chosen = { names: [...chosen.names], mode: chosen.mode === "all" ? "all" : "any" };
  paintButton(s);
  if (!s.panel.hidden && repaint) {
    paintPanel(s);
  }
  const clear = s.panel.querySelector(".tag-filter-clear");
  if (clear) {
    clear.disabled = s.chosen.names.length === 0;
  }
}

/**
 * Write the button: "Tags", or "Tags (2)" when two are chosen (pressed then).
 * @param {Object} s - the state of the filter.
 */
function paintButton(s) {
  const count = s.chosen.names.length;
  s.label.textContent = count > 0 ? t("ui.tags.filter_count", { count, number: formatNumber(count) }) : t("ui.tags.filter");
  s.button.setAttribute("aria-pressed", String(count > 0));
}

/**
 * Read the tags of the project and draw the panel.
 * @param {Object} s - the state of the filter.
 * @returns {Promise<void>} resolves when it is drawn.
 */
async function reload(s) {
  try {
    s.tags = await listTags(s.projectId);
  } catch {
    s.tags = [];
  }
  paintPanel(s);
}

/**
 * Draw the panel: what a tag is, a check box for each tag (or the empty state), then the mode and Clear.
 * @param {Object} s - the state of the filter.
 */
function paintPanel(s) {
  const chosen = (name) => s.chosen.names.some((item) => sameTag(item, name));
  const missing = s.chosen.names.filter((name) => !s.tags.some((tag) => sameTag(tag.name, name))).map((name) => ({ name, images: 0 }));
  const rows = [...s.tags, ...missing].map((tag) => el("label", { class: "check tag-filter-row" }, el("input", { type: "checkbox", value: tag.name, checked: chosen(tag.name) }), el("span", { class: "tag-text", text: tag.name }), el("span", { class: "muted tag-count", text: formatNumber(tag.images) })));
  const help = el("p", { class: "muted tag-filter-help", text: t("ui.tags.help") });  // what a tag is, on top
  if (rows.length === 0) {
    s.panel.replaceChildren(help, el("p", { class: "muted tag-filter-empty", text: t("ui.tags.filter_empty") }));
    return;
  }
  const mode = (value) => el("label", { class: "check" }, el("input", { type: "radio", name: `${s.panel.id}-mode`, value, checked: s.chosen.mode === value }), el("span", { text: value === "all" ? t("ui.tags.filter_all") : t("ui.tags.filter_any") }));
  const clear = el("button", { type: "button", class: "btn btn-ghost btn-sm tag-filter-clear", text: t("ui.tags.filter_clear"), disabled: s.chosen.names.length === 0 });
  clear.addEventListener("click", () => {
    choose(s, NO_TAGS, true);
    s.panel.querySelector("input")?.focus();  // the button is gone with the drawing: the focus stays in the panel
  });
  s.panel.replaceChildren(
    help,
    el("div", { class: "tag-filter-list" }, ...rows),
    el("fieldset", { class: "tag-filter-mode" }, el("legend", { class: "sr-only", text: t("ui.tags.filter_mode") }), mode("any"), mode("all")),
    el("div", { class: "tag-filter-foot" }, clear),
  );
}

/**
 * Take the choice of the panel.
 * @param {Object} s - the state of the filter.
 */
function readChoice(s) {
  const names = [...s.panel.querySelectorAll("input[type=checkbox]:checked")].map((input) => input.value);
  const mode = s.panel.querySelector("input[type=radio]:checked")?.value ?? s.chosen.mode;
  choose(s, { names, mode }, false);
}

/**
 * Make a choice and tell the page.
 * @param {Object} s - the state of the filter.
 * @param {{names: string[], mode: string}} chosen - the tags and the mode.
 * @param {boolean} repaint - draw the panel again.
 */
function choose(s, chosen, repaint) {
  set(s, chosen, repaint);
  s.onChange(s.chosen);
}
