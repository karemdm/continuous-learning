/**
 * The similarity map of Curation: the canvas with its tools, the colour option, the legend, the layout badge with
 * the install of the better layout, and the cluster list (the way to select a cluster with the keyboard). Drawing
 * is for desktop and tablet; a phone only taps points and clusters. The map reports a selection or a draft through
 * the hooks it is given; it never changes an image.
 * @module components/curation/curation-map
 */

import { ApiError, errorText } from "../../shell/api.js";
import { openDialog } from "../../shell/dialog.js";
import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { icon } from "../../shell/icons.js";
import { t } from "../../shell/i18n.js";
import { showToast } from "../../shell/toast.js";
import { embedBlock } from "./curation-embed.js";
import { waitForJob } from "./curation-jobs.js";
import { installUmap, readMap, startMap } from "./map-api.js";
import { homeView } from "./map-geometry.js";
import { renderMap } from "./map-render.js";
import { tipPlace, wireTools } from "./map-tools.js";

const TOOLS = [
  { id: "click", icon: "pointer" },
  { id: "box", icon: "box" },
  { id: "lasso", icon: "polygon" },
  { id: "pan", icon: "hand" },
];
const COLOR_MODES = ["class", "task", "role", "group"];
const TIP_SIZE = 140;  // px, the size of the hover tip before it is laid out

/**
 * Give the label of a tool.
 * @param {string} tool - `click`, `box`, `lasso` or `pan`.
 * @returns {string} the translated label.
 */
function toolLabel(tool) {
  const labels = { click: t("ui.curation.map.tool_click"), box: t("ui.curation.map.tool_box"), lasso: t("ui.curation.map.tool_lasso"), pan: t("ui.curation.map.tool_pan") };
  return labels[tool];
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
 * Create the map section.
 * @param {Object} options - what the map works on.
 * @param {{id: string, type: string}} options.project - the project and its annotation type.
 * @param {Array<{id: string, name: string, color: string}>} options.classes - its classes.
 * @param {Function} options.getTask - gives the task of the scope, or null.
 * @param {Function} options.getRegions - gives the saved regions.
 * @param {Function} options.onPick - called with `(ids, additive)` when points or a cluster are picked.
 * @param {Function} options.onDraft - called with the ids inside a drawn shape.
 * @param {Function} options.onEdit - called with `(index, world)` while a handle of a region moves.
 * @param {Function} options.onEmbed - called when the button of the "not embedded" state is pressed; it resolves
 *   when the embed job ended.
 * @param {AbortSignal} options.signal - aborting it stops the tools.
 * @returns {Object} the section: `element`, `m` (its state), `load()`, `repaint()`, `texts()`, `select(ids)`,
 *   `clearDraft()`, `setLayoutAction(visible)`.
 */
export function createMapSection(options) {
  const m = createState(options);
  buildParts(m);
  wireTools(m, m.canvas, options.signal);
  new ResizeObserver(() => resize(m)).observe(m.frame);
  return { element: m.element, m, load: () => load(m), repaint: () => repaint(m), select: (ids) => select(m, ids), clearDraft: () => clearDraft(m) };
}

/**
 * Make the state of the map.
 * @param {Object} options - the options of `createMapSection`.
 * @returns {Object} the state.
 */
function createState(options) {
  const m = { ...options, data: null, view: homeView(), size: { width: 600, height: 600 }, tool: "click", colorBy: "class", selected: new Set(), draft: null, editing: null, handleHover: -1, gesture: null, legend: [], hover: -1, focusCluster: null, visibleRegions: new Set(), chosenRegions: new Set(), regions: [] };
  m.classes = options.classes;
  m.hooks = {
    repaint: () => repaint(m),
    onPick: (indices, additive, cluster = -1) => pick(m, indices, additive, cluster),
    onDraft: (indices) => options.onDraft(indices.map((index) => m.data.ids[index])),
    onEdit: (index, world) => options.onEdit(index, world),
    onHover: (index, px, py) => hover(m, index, px, py),
  };
  return m;
}

/**
 * Build the toolbar, the canvas, the layout line, the legend and the cluster list.
 * @param {Object} m - the map state.
 */
function buildParts(m) {
  m.canvas = el("canvas", { class: "cur-canvas", tabindex: "0", role: "img" });
  m.tip = el("div", { class: "cur-tip", hidden: true });
  m.frame = el("div", { class: "cur-map-frame" }, m.canvas, m.tip);
  m.toolbar = el("div", { class: "cur-map-tools", role: "toolbar" });
  m.layoutLine = el("div", { class: "cur-layout" });
  m.legendList = el("ul", { class: "cur-legend" });
  m.clusterList = el("ul", { class: "cur-clusters", "aria-label": t("ui.curation.map.clusters") });
  m.message = el("div", { class: "muted cur-map-message", hidden: true });
  m.element = el("section", { class: "cur-map", "aria-label": t("ui.curation.map.title") }, m.toolbar, m.layoutLine, m.message, m.frame, m.legendList, m.clusterList);
  m.canvas.addEventListener("keydown", (event) => event.key === "Escape" && escape(m));
  m.clusterList.addEventListener("keydown", (event) => clusterKey(m, event));
}

/**
 * Answer Esc on the map or in the cluster list: a draft shape is thrown away first, else the selection clears.
 * @param {Object} m - the map state.
 */
function escape(m) {
  if (m.draft !== null) {
    clearDraft(m);
    return;
  }
  pick(m, [], false);
}

/**
 * Move between the cluster buttons with the arrow keys, Home and End, and clear the selection with Esc.
 * @param {Object} m - the map state.
 * @param {KeyboardEvent} event - the key pressed.
 */
function clusterKey(m, event) {
  if (event.key === "Escape") {
    event.preventDefault();
    escape(m);
    return;
  }
  const steps = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 };
  const buttons = [...m.clusterList.querySelectorAll("button")];
  const at = buttons.indexOf(document.activeElement);
  if (at < 0 || !(event.key in steps || event.key === "Home" || event.key === "End")) {
    return;
  }
  event.preventDefault();
  const last = buttons.length - 1;
  const target = event.key === "Home" ? 0 : event.key === "End" ? last : Math.max(0, Math.min(last, at + steps[event.key]));
  buttons[target].focus();
}

/**
 * Read the map again for the scope and draw it.
 * @param {Object} m - the map state.
 * @returns {Promise<void>} resolves when drawn.
 */
async function load(m) {
  try {
    m.data = await readMap(m.project.id, m.project.type, m.getTask());
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    m.data = { ready: false, reason: "unavailable" };
  }
  m.regions = m.getRegions();
  repaint(m);
}

/**
 * Draw the toolbar, the layout line, the message, the canvas, the legend and the cluster list.
 * @param {Object} m - the map state.
 */
function repaint(m) {
  const ready = m.data?.ready === true;
  m.regions = m.getRegions();
  m.canvas.style.touchAction = m.tool === "click" ? "pan-y" : "none";
  m.frame.hidden = !ready;
  m.message.hidden = ready;
  paintMessage(m);
  paintToolbar(m);
  paintLayoutLine(m);
  if (!ready) {
    m.legendList.replaceChildren();
    m.clusterList.replaceChildren();
    return;
  }
  m.canvas.setAttribute("aria-label", t("ui.curation.map.aria", { count: formatNumber(m.data.count), method: m.data.method === "umap" ? "UMAP" : "PCA" }));
  renderMap(m);
  paintLegend(m);
  paintClusters(m);
}

/**
 * Write why there is no map; before the images are embedded, with the button that embeds them.
 * @param {Object} m - the map state.
 */
function paintMessage(m) {
  if (m.data?.reason === "not_embedded") {
    m.message.replaceChildren(embedBlock(m.onEmbed));
    return;
  }
  m.message.textContent = messageFor(m.data);
}

/**
 * Say why there is no map.
 * @param {Object|null} data - the map answer.
 * @returns {string} the sentence.
 */
function messageFor(data) {
  if (data === null) {
    return t("ui.curation.map.loading");
  }
  if (data.reason === "too_few") {
    return t("ui.curation.map.too_few");
  }
  if (data.reason === "unavailable") {
    return t("ui.curation.unavailable");
  }
  return data.ready ? "" : t("ui.curation.not_embedded");
}

/**
 * Draw the tools, the colour option and the buttons that clear the selection and come back to the whole map.
 * @param {Object} m - the map state.
 */
function paintToolbar(m) {
  const buttons = TOOLS.map((tool) => {
    const button = el("button", { type: "button", class: "btn btn-secondary btn-sm cur-tool", "data-tool": tool.id, "aria-pressed": String(m.tool === tool.id), title: toolLabel(tool.id), onclick: () => setTool(m, tool.id) }, icon(tool.icon), el("span", { text: toolLabel(tool.id) }));
    return button;
  });
  const colour = el("select", { class: "input cur-color", "aria-label": t("ui.curation.map.colour_by") }, ...COLOR_MODES.map((mode) => el("option", { value: mode, text: colorLabel(mode), selected: mode === m.colorBy })));
  colour.addEventListener("change", () => {
    m.colorBy = colour.value;
    repaint(m);
  });
  m.toolbar.replaceChildren(...buttons, el("label", { class: "cur-color-label" }, el("span", { text: t("ui.curation.map.colour_by") }), colour), el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.curation.map.reset_view"), onclick: () => resetView(m) }), el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.curation.map.clear"), onclick: () => m.onPick([], false) }));
}

/**
 * Change the tool.
 * @param {Object} m - the map state.
 * @param {string} tool - the tool.
 */
function setTool(m, tool) {
  m.tool = tool;
  repaint(m);
}

/**
 * Come back to the whole map.
 * @param {Object} m - the map state.
 */
function resetView(m) {
  m.view = homeView();
  repaint(m);
}

/**
 * Draw the line that says how the layout is made and offers the better layout or an update.
 * @param {Object} m - the map state.
 */
function paintLayoutLine(m) {
  const data = m.data;
  if (data?.ready !== true) {
    m.layoutLine.replaceChildren();
    return;
  }
  const parts = [el("span", { class: "cur-badge", text: t("ui.curation.map.layout", { method: data.method === "umap" ? "UMAP" : "PCA" }) })];
  if (data.umap.installable) {
    parts.push(el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.curation.map.install"), onclick: () => askInstall(m) }));
  }
  if (!data.fresh) {
    parts.push(el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.curation.map.update"), onclick: () => update(m) }));
  }
  m.layoutLine.replaceChildren(...parts);
}

/**
 * Ask for the consent to install the better layout, naming the licence and the purpose.
 * @param {Object} m - the map state.
 */
function askInstall(m) {
  const failure = el("p", { class: "field-error", role: "alert" });
  openDialog({
    title: t("ui.curation.map.install_title"),
    body: el("div", { class: "form" }, el("p", { text: t("ui.curation.map.install_body") }), el("p", { class: "muted", text: t("ui.curation.map.install_licence") }), failure),
    actions: [{ label: t("ui.curation.map.install_go"), kind: "primary", onClick: () => runInstall(m, failure) }],
  });
}

/**
 * Install the better layout, wait for it and offer the update.
 * @param {Object} m - the map state.
 * @param {HTMLElement} failure - where a refusal is written.
 * @returns {Promise<boolean|undefined>} false keeps the dialog open after a refusal.
 */
async function runInstall(m, failure) {
  try {
    const job = await installUmap();
    showToast(t("ui.curation.map.installing"), { kind: "ok" });
    const done = await waitForJob(job.id);
    if (done === null || done.state !== "done") {
      failure.textContent = t("ui.curation.map.install_failed");
      return false;
    }
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    failure.textContent = errorText(error);
    return false;
  }
  showToast(t("ui.curation.map.installed"), { kind: "ok" });
  await load(m);
  return undefined;
}

/**
 * Run the map job (it uses UMAP when installed) and read the map again.
 * @param {Object} m - the map state.
 * @returns {Promise<void>} resolves when drawn.
 */
async function update(m) {
  try {
    const job = await startMap(m.project.id);
    showToast(t("ui.curation.map.updating"), { kind: "ok" });
    await waitForJob(job.id);
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    showToast(errorText(error), { kind: "error" });
    return;
  }
  await load(m);
}

/**
 * Draw the legend of the colours.
 * @param {Object} m - the map state.
 */
function paintLegend(m) {
  m.legendList.replaceChildren(...m.legend.map((item) => el("li", {}, el("span", { class: "cur-swatch", style: `background:${item.color}` }), el("span", { text: item.text }))));
}

/**
 * Draw the cluster list: one button per cluster, the way to select a cluster without a pointer.
 * @param {Object} m - the map state.
 */
function paintClusters(m) {
  m.clusterList.replaceChildren(
    ...m.data.clusters.map((cluster) => {
      const text = cluster.class === null ? t("ui.curation.map.cluster_plain", { id: cluster.id + 1, count: cluster.size }) : t("ui.curation.map.cluster_mostly", { id: cluster.id + 1, count: cluster.size, name: cluster.class, share: Math.round((cluster.share ?? 0) * 100) });
      return el("li", {}, el("button", { type: "button", class: "btn btn-secondary btn-sm", text, "data-cluster": String(cluster.id), "aria-pressed": String(m.focusCluster === cluster.id), onclick: () => pickCluster(m, cluster.id) }));
    }),
  );
}

/**
 * Select every image of a cluster.
 * @param {Object} m - the map state.
 * @param {number} cluster - the cluster number.
 */
function pickCluster(m, cluster) {
  const indices = m.data.cluster.flatMap((number, index) => (number === cluster ? [index] : []));
  pick(m, indices, false, cluster);
}

/**
 * Report a pick of points or of a cluster.
 * @param {Object} m - the map state.
 * @param {number[]} indices - the points picked.
 * @param {boolean} additive - whether to add them to the selection.
 * @param {number} [cluster] - the cluster, when one was picked.
 */
function pick(m, indices, additive, cluster = -1) {
  const ids = indices.map((index) => m.data.ids[index]);
  m.focusCluster = cluster >= 0 ? cluster : null;
  m.draft = null;
  m.onPick(ids, additive);
  for (const button of m.clusterList.querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(m.focusCluster !== null && button.dataset.cluster === String(m.focusCluster)));  // in place: the keyboard focus stays
  }
}

/**
 * Show the name and thumbnail of the point under the pointer; the tip follows the pointer, 16 px away.
 * @param {Object} m - the map state.
 * @param {number} index - the point, or -1.
 * @param {number} px - canvas x.
 * @param {number} py - canvas y.
 */
function hover(m, index, px, py) {
  if (index !== m.hover) {
    m.hover = index;
    m.tip.hidden = index < 0;
    if (index >= 0) {
      const id = m.data.ids[index];
      m.tip.replaceChildren(el("img", { src: `/api/images/${id}/thumb`, alt: "" }), el("span", { text: id }));
    }
  }
  if (index < 0) {
    return;
  }
  const [x, y] = tipPlace(px, py, m.size, { width: m.tip.offsetWidth || TIP_SIZE, height: m.tip.offsetHeight || TIP_SIZE });
  m.tip.style.insetInlineStart = `${x}px`;
  m.tip.style.insetBlockStart = `${y}px`;
}

/**
 * Mark the selected images on the map.
 * @param {Object} m - the map state.
 * @param {string[]} ids - the images.
 */
function select(m, ids) {
  m.selected = new Set(ids);
  if (m.data?.ready === true) {
    renderMap(m);
  }
}

/**
 * Throw the draft shape away.
 * @param {Object} m - the map state.
 */
function clearDraft(m) {
  m.draft = null;
  m.hooks.repaint();
}

/**
 * Fit the canvas to its frame.
 * @param {Object} m - the map state.
 */
function resize(m) {
  const width = m.frame.clientWidth;
  if (width > 0) {
    m.size = { width, height: Math.min(width, 640) };
    m.canvas.style.inlineSize = `${m.size.width}px`;
    m.canvas.style.blockSize = `${m.size.height}px`;
    if (m.data?.ready === true) {
      renderMap(m);
    }
  }
}
