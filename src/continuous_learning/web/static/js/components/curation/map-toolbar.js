/**
 * The toolbar of the Curation map, in three groups on one row: the tools (Select, Box, Lasso, Pan), the view
 * (Colour by and the Show clusters switch, remembered per project) and the map (Fit to view and the Map options menu, which holds Recompute map,
 * Install UMAP layout (when it can be installed) and the clustering method, map-clustering.js). The canvas gets floating zoom buttons at its bottom end and a "?" that lists the keys.
 * The keys work only while the map has the focus: V, B, L and H pick a tool (holding Space pans), 0 fits the map
 * to the view, + and − zoom, C shows or hides the clusters and ? shows the keys. The letters and 0 are physical keys
 * declared in `shell/key-catalog.js` (Settings > Shortcuts can change them); Space, +, − and ? are fixed.
 * @module components/curation/map-toolbar
 */

import { el } from "../../shell/dom.js";
import { icon } from "../../shell/icons.js";
import { hotkeyLabel, isHotkey, isPlainPress } from "../../shell/hotkeys.js";
import { t } from "../../shell/i18n.js";
import { readSetting, writeSetting } from "../../shell/store.js";
import { createPopover } from "../popover.js";
import { clusteringPart } from "./map-clustering.js";
import { fittedView, zoomAt } from "./map-geometry.js";

/** The tools, their icon and the shortcut that picks them. */
export const TOOLS = [
  { id: "click", icon: "pointer", key: "map.select" },
  { id: "box", icon: "box", key: "map.box" },
  { id: "lasso", icon: "polygon", key: "map.lasso" },
  { id: "pan", icon: "hand", key: "map.pan" },
];
/** The fixed keys of the map, by the character typed (the same symbol on every layout). */
const CHAR_KEYS = { "+": "zoom-in", "=": "zoom-in", "-": "zoom-out", "−": "zoom-out", "?": "shortcuts" };
const COLOR_MODES = ["class", "task", "role", "group"];
const ZOOM_STEP = 1.25;

/**
 * Give the label and the one-line tooltip of a tool.
 * @param {string} tool - `click`, `box`, `lasso` or `pan`.
 * @returns {{label: string, tip: string}} the translated texts.
 */
function toolTexts(tool) {
  const texts = {
    click: { label: t("ui.curation.map.tool_click"), tip: t("ui.curation.map.tip_click") },
    box: { label: t("ui.curation.map.tool_box"), tip: t("ui.curation.map.tip_box") },
    lasso: { label: t("ui.curation.map.tool_lasso"), tip: t("ui.curation.map.tip_lasso") },
    pan: { label: t("ui.curation.map.tool_pan"), tip: t("ui.curation.map.tip_pan") },
  };
  return texts[tool];
}

/**
 * Give the label of a colour option.
 * @param {string} mode - `class`, `task`, `role` or `group`.
 * @returns {string} the translated label.
 */
function colorLabel(mode) {
  const labels = { class: t("ui.curation.map.by_class"), task: t("ui.curation.map.by_task"), role: t("ui.curation.map.by_role"), group: t("ui.curation.map.by_group") };
  return labels[mode];
}

/**
 * Write the keys of a shortcut of the map as `aria-keyshortcuts` wants them.
 * @param {string} id - the shortcut, for example "map.lasso".
 * @returns {string} for example "L" or "Shift+L".
 */
function ariaKeys(id) {
  return hotkeyLabel(id).replaceAll(" + ", "+");
}

/**
 * Give the keys of the map and what each does, in the order of the shortcuts list.
 * @returns {Array<[string, string]>} the key and its translated meaning.
 */
export function mapShortcuts() {
  return [
    ...TOOLS.map((tool) => [hotkeyLabel(tool.key), toolTexts(tool.id).label]),
    [t("ui.curation.map.key_space"), t("ui.curation.map.tool_pan")],
    [hotkeyLabel("map.fit"), t("ui.curation.map.fit")],
    ["+", t("ui.curation.map.zoom_in")],
    ["−", t("ui.curation.map.zoom_out")],
    [hotkeyLabel("map.clusters"), t("ui.curation.map.show_clusters")],
    ["?", t("ui.curation.map.shortcuts")],
    ["Esc", t("ui.curation.map.key_escape")],
  ];
}

/**
 * Build the toolbar once; `syncToolbar` keeps it in step with the map afterwards.
 * @param {Object} m - the map state (`toolbar`, `tool`, `colorBy`, `hooks`).
 * @param {{install: Function, recompute: Function, cluster: Function}} actions - what the Map options menu runs.
 */
export function buildToolbar(m, actions) {
  m.toolButtons = TOOLS.map((tool) => el("button", { type: "button", class: "btn btn-secondary btn-sm cur-tool", "data-tool": tool.id, "aria-pressed": "false", "aria-keyshortcuts": ariaKeys(tool.key), title: toolTexts(tool.id).tip, onclick: () => setTool(m, tool.id) }, icon(tool.icon), el("span", { text: toolTexts(tool.id).label })));
  const tools = el("div", { class: "cur-toolgroup cur-tools", role: "group", "aria-label": t("ui.curation.map.tools") }, ...m.toolButtons);
  m.colourSelect = el("select", { class: "input cur-color", "aria-label": t("ui.curation.map.colour_by") }, ...COLOR_MODES.map((mode) => el("option", { value: mode, text: colorLabel(mode) })));
  m.colourSelect.addEventListener("change", () => {
    m.colorBy = m.colourSelect.value;
    m.hooks.repaint();
  });
  m.clustersSwitch = el("button", { type: "button", role: "switch", class: "btn btn-secondary btn-sm cur-switch", "aria-checked": "true", "aria-label": t("ui.curation.map.show_clusters"), "aria-keyshortcuts": ariaKeys("map.clusters"), onclick: () => toggleClusters(m) }, el("span", { class: "cur-switch-track", "aria-hidden": "true" }), el("span", { class: "cur-switch-long", text: t("ui.curation.map.show_clusters") }), el("span", { class: "cur-switch-short", "aria-hidden": "true", text: t("ui.curation.map.clusters") }));
  const view = el("div", { class: "cur-toolgroup cur-view" }, el("label", { class: "cur-color-label" }, el("span", { text: t("ui.curation.map.colour_by") }), m.colourSelect), m.clustersSwitch);
  const group = el("div", { class: "cur-toolgroup cur-mapgroup" }, optionsMenu(m, actions));
  m.toolbar.replaceChildren(tools, view, group);
}

/**
 * Show the tool in use and the colour option on the toolbar.
 * @param {Object} m - the map state.
 */
export function syncToolbar(m) {
  for (const button of m.toolButtons) {
    button.setAttribute("aria-pressed", String(button.dataset.tool === m.tool));
  }
  m.colourSelect.value = m.colorBy;
  m.clustersSwitch.setAttribute("aria-checked", String(m.showClusters));
}

/**
 * Give the key under which a project keeps the Show clusters switch.
 * @param {string} projectId - the project.
 * @returns {string} the key of the setting.
 */
function clustersKey(projectId) {
  return `curation_clusters.${projectId}`;
}

/**
 * Read whether a project shows its clusters on the map (on by default).
 * @param {string} projectId - the project.
 * @returns {boolean} true when the clusters are shown.
 */
export function clustersShown(projectId) {
  return readSetting(clustersKey(projectId), "on") !== "off";
}

/**
 * Show or hide the clusters (hulls, numbers and the cluster list) and remember it for the project. Hidden, a click
 * picks points only and a picked cluster is let go.
 * @param {Object} m - the map state.
 */
function toggleClusters(m) {
  m.showClusters = !m.showClusters;
  writeSetting(clustersKey(m.project.id), m.showClusters ? "on" : "off");
  if (!m.showClusters) {
    m.focusCluster = null;
  }
  m.hooks.repaint();
  m.onClusters?.();
}

/**
 * Build the Map options menu: Recompute map, Install UMAP layout (while the layout is PCA and it can be installed) and
 * Clustering, with the layout line once it is UMAP.
 * @param {Object} m - the map state.
 * @param {{install: Function, recompute: Function, cluster: Function}} actions - what the items run.
 * @returns {HTMLElement} the menu (button and panel).
 */
function optionsMenu(m, actions) {
  const button = el("button", { type: "button", class: "btn btn-icon btn-secondary", "aria-label": t("ui.curation.map.options"), title: t("ui.curation.map.options"), "aria-haspopup": "true" }, icon("sliders"));
  const panel = el("div", { class: "popover-panel cur-options", role: "group", "aria-label": t("ui.curation.map.options"), hidden: true });
  const wrapper = el("div", { class: "popover" }, button, panel);
  const popover = createPopover({ wrapper, button, panel, onOpen: () => paintOptions(m, actions, panel, () => popover.close(false)) });
  m.options = { panel, actions, close: () => popover.close(false) };
  return wrapper;
}

/**
 * Paint the Map options panel again when it is open, so that it follows a map job that starts or ends.
 * @param {Object} m - the map state (`options` from the toolbar).
 */
export function refreshOptions(m) {
  if (m.options && !m.options.panel.hidden) {
    paintOptions(m, m.options.actions, m.options.panel, m.options.close);
  }
}

/**
 * Fill the Map options panel for the map now shown; while a map job runs, Recompute map says so.
 * @param {Object} m - the map state (`data`: `method`, `fresh`, `umap.installable`; `updating` while a job runs).
 * @param {{install: Function, recompute: Function, cluster: Function}} actions - what the items run.
 * @param {HTMLElement} panel - the panel.
 * @param {Function} close - closes the panel.
 */
function paintOptions(m, actions, panel, close) {
  const data = m.data ?? {};
  const pca = data.method !== "umap";
  const busy = m.updating ? t("ui.curation.map.updating") : null;
  const parts = [
    pca ? null : el("p", { class: "cur-options-line", text: t("ui.curation.map.layout", { method: "UMAP" }) }),
    optionItem("redo", t("ui.curation.map.recompute"), busy ?? (data.fresh === true ? t("ui.curation.map.recompute_fresh") : null), () => {
      close();
      actions.recompute();
    }),
    pca && data.umap?.installable ? optionItem("download", t("ui.curation.map.install"), null, () => {
      close();
      actions.install();
    }, t("ui.curation.map.layout_help")) : null,
    data.ready ? clusteringPart(data.clustering, (choice) => {
      close();
      actions.cluster(choice);
    }) : null,
  ];
  panel.replaceChildren(...parts.filter(Boolean));
}

/**
 * Build one item of the Map options panel; with a reason it is disabled and says why.
 * @param {string} iconName - its icon.
 * @param {string} text - its text.
 * @param {string|null} reason - why it changes nothing now, or null when it can run.
 * @param {Function} onClick - what it does.
 * @param {string|null} [hint=null] - a line under the text that says what the item gives; the item still runs.
 * @returns {HTMLElement} the item.
 */
function optionItem(iconName, text, reason, onClick, hint = null) {
  const note = reason ?? hint;
  const label = el("span", { class: "cur-option-text" }, el("span", { text }), note ? el("span", { class: "muted cur-option-reason", text: note }) : null);
  return el("button", { type: "button", class: "menu-item popover-item", disabled: reason !== null, onclick: onClick }, icon(iconName), label);
}

/**
 * Build the floating controls of the canvas: Zoom in, Zoom out, Fit to view and the "?" that lists the keys.
 * @param {Object} m - the map state.
 * @returns {HTMLElement} the controls.
 */
export function buildZoomControls(m) {
  const button = el("button", { type: "button", class: "btn btn-icon btn-secondary", "aria-label": t("ui.curation.map.shortcuts"), title: t("ui.curation.map.shortcuts"), "aria-keyshortcuts": "?" }, icon("help"));
  const rows = mapShortcuts().flatMap(([key, text]) => [el("dt", {}, el("kbd", { text: key })), el("dd", { text })]);
  const panel = el("div", { class: "popover-panel cur-keys", role: "dialog", "aria-label": t("ui.curation.map.shortcuts"), hidden: true }, el("p", { class: "cur-options-line", text: t("ui.curation.map.shortcuts") }), el("dl", { class: "cur-keys-list" }, ...rows));
  const wrapper = el("div", { class: "popover" }, button, panel);
  m.shortcuts = createPopover({ wrapper, button, panel });
  return el(
    "div",
    { class: "cur-zoom" },
    zoomButton("plus", t("ui.curation.map.zoom_in"), "+", () => zoomBy(m, ZOOM_STEP)),
    zoomButton("minus", t("ui.curation.map.zoom_out"), "-", () => zoomBy(m, 1 / ZOOM_STEP)),
    zoomButton("fit", t("ui.curation.map.fit"), "0", () => fitView(m)),
    wrapper,
  );
}

/**
 * Build one floating zoom button.
 * @param {string} iconName - its icon.
 * @param {string} label - its accessible name and tooltip.
 * @param {string} key - its key.
 * @param {Function} onClick - what it does.
 * @returns {HTMLElement} the button.
 */
function zoomButton(iconName, label, key, onClick) {
  return el("button", { type: "button", class: "btn btn-icon btn-secondary", "aria-label": label, title: label, "aria-keyshortcuts": key, onclick: onClick }, icon(iconName));
}

/**
 * Change the tool.
 * @param {Object} m - the map state.
 * @param {string} tool - the tool.
 */
export function setTool(m, tool) {
  m.tool = tool;
  m.hooks.repaint();
}

/**
 * Come back to the whole map: every point, as large as the canvas allows.
 * @param {Object} m - the map state.
 */
function fitView(m) {
  m.fit = fittedView(m.data, m.size);
  m.view = m.fit;
  m.hooks.repaint();
}

/**
 * Zoom on the centre of the map.
 * @param {Object} m - the map state.
 * @param {number} factor - more than 1 zooms in.
 */
function zoomBy(m, factor) {
  m.view = zoomAt(m.view, m.size, m.size.width / 2, m.size.height / 2, factor);
  m.hooks.repaint();
}

/**
 * Give what a key pressed on the map does.
 * @param {KeyboardEvent} event - the key.
 * @returns {string|null} `tool:<id>`, `pan-hold`, `fit`, `zoom-in`, `zoom-out`, `clusters`, `shortcuts`, or null for
 *   another key.
 */
export function keyAction(event) {
  const tool = TOOLS.find((entry) => isHotkey(entry.key, event));
  if (tool) {
    return `tool:${tool.id}`;
  }
  if (isHotkey("map.fit", event)) {
    return "fit";
  }
  if (isHotkey("map.clusters", event)) {
    return "clusters";
  }
  if (!isPlainPress(event)) {
    return null;
  }
  return event.code === "Space" ? "pan-hold" : CHAR_KEYS[event.key] ?? null;
}

/**
 * Answer a key pressed while the map has the focus.
 * @param {Object} m - the map state.
 * @param {KeyboardEvent} event - the key.
 */
export function mapKeyDown(m, event) {
  const action = keyAction(event);
  if (action === null) {
    return;
  }
  event.preventDefault();
  if (action.startsWith("tool:")) {
    setTool(m, action.slice(5));
  } else if (action === "pan-hold") {
    holdPan(m, event);
  } else if (action === "fit") {
    fitView(m);
  } else if (action === "clusters") {
    toggleClusters(m);
  } else if (action === "shortcuts") {
    m.shortcuts.open();
  } else {
    zoomBy(m, action === "zoom-in" ? ZOOM_STEP : 1 / ZOOM_STEP);
  }
}

/**
 * Pan while Space is held; the tool in use comes back when it is released.
 * @param {Object} m - the map state.
 * @param {KeyboardEvent} event - the key.
 */
function holdPan(m, event) {
  if (event.repeat || m.heldTool) {
    return;
  }
  m.heldTool = m.tool;
  setTool(m, "pan");
}

/**
 * Give the tool back when Space is released.
 * @param {Object} m - the map state.
 * @param {KeyboardEvent} event - the key.
 */
export function mapKeyUp(m, event) {
  if (event.code === "Space" && m.heldTool) {
    const tool = m.heldTool;
    m.heldTool = null;
    setTool(m, tool);
  }
}
