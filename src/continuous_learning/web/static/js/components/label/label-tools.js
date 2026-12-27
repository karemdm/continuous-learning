/**
 * The tool rail of the Label workspace: a vertical strip of big buttons left of the image (a small floating strip
 * on a phone). It holds the tools of the annotation type being labelled and a few view buttons (the queue of
 * images, the image adjustments). Only what exists is listed: classification has one tool, detection has Select
 * and move (V), Box (B) and Pan (hold Space), the segmentation types have Select, Polygon (P), Brush (R), Eraser (E)
 * Click-to-segment (S) and Pan (docs/UX.md 4.1), with no ghost buttons.
 * @module components/label/label-tools
 */

import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";

/** The tools of the segmentation types: Select (V), Polygon (P), Brush (R), Eraser (E), Click-to-segment (S) and Pan
 *. */
const SHAPE_TOOLS = [
  { id: "select", icon: "pointer", label: "ui.label.tool.select", caption: "ui.label.tool.select_short" },
  { id: "polygon", icon: "polygon", label: "ui.label.tool.polygon", caption: "ui.label.tool.polygon_short" },
  { id: "brush", icon: "brush", label: "ui.label.tool.brush", caption: "ui.label.tool.brush_short" },
  { id: "eraser", icon: "eraser", label: "ui.label.tool.eraser", caption: "ui.label.tool.eraser_short" },
  { id: "segment", icon: "segment", label: "ui.label.tool.segment", caption: "ui.label.tool.segment_short" },
  { id: "pan", icon: "hand", label: "ui.label.tool.pan", caption: "ui.label.tool.pan_short" },
];

/**
 * The tools of each annotation type, in the order of the rail. A tool has an `id`, an `icon`, the text keys of
 * its name (`label`, a sentence that says what it does) and its caption (`caption`, one short word).
 * @type {Object<string, Array<{id: string, icon: string, label: string, caption: string}>>}
 */
export const TOOLS = {
  classification: [{ id: "classify", icon: "tag", label: "ui.label.tool.classify", caption: "ui.label.tool.classify_short" }],
  detection: [
    { id: "select", icon: "pointer", label: "ui.label.tool.select", caption: "ui.label.tool.select_short" },
    { id: "box", icon: "box", label: "ui.label.tool.box", caption: "ui.label.tool.box_short" },
    { id: "pan", icon: "hand", label: "ui.label.tool.pan", caption: "ui.label.tool.pan_short" },
  ],
  segmentation: SHAPE_TOOLS,
};

/**
 * Give the tools of a type that the rail lists: none when the type has a single tool, always on (classification
 * classifies), since a button with nothing to switch only takes room.
 * @param {string} type - the annotation type.
 * @returns {Array<Object>} the tools, in the order of the rail.
 */
export function railTools(type) {
  const tools = TOOLS[type] ?? [];
  return tools.length > 1 ? tools : [];
}

/**
 * Write the name, caption and state of one button.
 * @param {Map<string, Object>} state - the items by id.
 * @param {Map<string, HTMLElement>} buttons - the buttons by id.
 * @param {string} id - the item id.
 */
function paintButton(state, buttons, id) {
  const item = state.get(id);
  const button = buttons.get(id);
  button.setAttribute("aria-pressed", String(item.pressed));
  const name = [item.label, item.reason, item.note].filter(Boolean).map((key) => t(key)).join(". ");
  button.setAttribute("aria-label", name);
  button.setAttribute("aria-disabled", item.disabled ? "true" : "false");
  button.classList.toggle("is-disabled", item.disabled);
  button.title = name;
  button.classList.toggle("is-marked", item.marked);
  button.hidden = item.hidden;
  button.querySelector(".tool-caption").textContent = t(item.caption);
  if (item.keys) {
    button.setAttribute("aria-keyshortcuts", item.keys);
  }
}

/**
 * Change a field of an item and draw it.
 * @param {Map<string, Object>} state - the items by id.
 * @param {Map<string, HTMLElement>} buttons - the buttons by id.
 * @param {string} id - the item id.
 * @param {Object} change - the fields to set.
 */
function updateButton(state, buttons, id, change) {
  Object.assign(state.get(id), change);
  paintButton(state, buttons, id);
}

/**
 * Create the rail.
 * @param {Object} options - how it works.
 * @param {Array<{id: string, icon: string, label: string, caption: string, keys?: string, pressed?: boolean, onClick?: Function}>} options.items
 *   - the buttons in order (text keys, not texts). Tools and view buttons look the same; `onClick` is optional
 *   for a tool that is always active; `keys` is the `aria-keyshortcuts` of a button whose name gives its key.
 * @returns {Object} the rail: `element`, `setPressed(id, pressed)`, `setLabel(id, key)`, `setMarked(id, marked)`,
 *   `setDisabled(id, disabled, reason)` (the button stays, `aria-disabled`, and the reason, a text key written in
 *   the language in use at each paint, is its tooltip and part of its name), `setHidden(id, hidden)` (a view that has nothing to show on this image),
 *   `setNote(id, note)` (a text key said after the name, in its tooltip too, while the button keeps its name and
 *   state; "" for none) and `refresh()` (texts again).
 */
export function createToolRail({ items }) {
  const state = new Map(items.map((item) => [item.id, { ...item, pressed: item.pressed ?? false, marked: false, disabled: false, reason: "", note: "", hidden: false }]));
  const buttons = new Map();
  const element = el("div", { class: "tool-rail", role: "toolbar", "aria-orientation": "vertical" });
  const paint = (id) => paintButton(state, buttons, id);
  const update = (id, change) => updateButton(state, buttons, id, change);

  for (const item of items) {
    const button = el(
      "button",
      { type: "button", class: "tool-button", "data-tool": item.id, onclick: () => item.onClick?.() },
      icon(item.icon),
      el("span", { class: "tool-caption", "aria-hidden": "true" }),
      el("span", { class: "tool-dot", "aria-hidden": "true" }),
    );
    buttons.set(item.id, button);
    element.append(button);
    paint(item.id);
  }

  element.setAttribute("aria-label", t("ui.label.tools"));
  return {
    element,
    setPressed: (id, pressed) => update(id, { pressed }),
    setLabel: (id, key) => update(id, { label: key }),
    setMarked: (id, marked) => update(id, { marked }),
    setDisabled: (id, disabled, reason = "") => update(id, { disabled, reason }),
    setHidden: (id, hidden) => update(id, { hidden }),
    setNote: (id, note) => update(id, { note }),
    refresh() {
      element.setAttribute("aria-label", t("ui.label.tools"));
      state.forEach((_, id) => paint(id));
    },
  };
}
