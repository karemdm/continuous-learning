/**
 * The similarity map of Curation: the toolbar (map-toolbar.js: tools, Colour by, Fit to view and Map options with
 * the layout, Recompute map and Install UMAP layout), the canvas with its floating zoom buttons, the legend and the
 * cluster list (the way to select a cluster with the keyboard). Drawing
 * is for desktop and tablet; a phone only taps points and clusters. The map reports a selection or a draft through
 * the hooks it is given; it never changes an image.
 * @module components/curation/curation-map
 */

import { ApiError, errorText } from "../../shell/api.js";
import { openDialog } from "../../shell/dialog.js";
import { el } from "../../shell/dom.js";
import { formatNumber } from "../../shell/format.js";
import { currentLanguage, t } from "../../shell/i18n.js";
import { pollJob } from "../../shell/poll.js";
import { showToast } from "../../shell/toast.js";
import { embedBlock, partialBlock } from "./curation-embed.js";
import { installUmap, readMap, setClustering, startMap } from "./map-api.js";
import { fittedView, homeView } from "./map-geometry.js";
import { renderMap } from "./map-render.js";
import { buildToolbar, buildZoomControls, clustersShown, mapKeyDown, mapKeyUp, refreshOptions, syncToolbar } from "./map-toolbar.js";
import { tipPlace, wireTools } from "./map-tools.js";

const NARROW = "(max-width: 767px)";  // a phone: Select only
const TIP_SIZE = 140;  // px, the size of the hover tip before it is laid out
const TIP_REST_MS = 120;  // the pointer rests this long on a point before its thumbnail is asked for
const FILL_FROM = 1100;  // px of the window from which the map fills its height (side by side with the Regions)
const FILL_MIN = 480;  // px, the lowest map that fills the height
const FILL_GAP = 16;  // px kept free under the map card, so its edge shows above the bottom of the window
const SQUARE_MAX = 640;  // px, the highest map stacked under the checks (a tablet, a phone)

/**
 * Give the height of the map: side by side (a window of 1100 px or more) it fills the room the window has left
 * under everything above it, never below 480 px; stacked it is a square of at most 640 px.
 * @param {number} width - the width of the map, in px.
 * @param {{width: number, height: number}} viewport - the size of the window, in px.
 * @param {number} [around=0] - px of the page taken above the map (from the top of the page) and under it.
 * @returns {number} the height, in px.
 */
export function mapHeight(width, viewport, around = 0) {
  if (viewport.width >= FILL_FROM) {
    return Math.max(FILL_MIN, Math.floor(viewport.height - around));
  }
  return Math.min(width, SQUARE_MAX);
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
 * @param {Function} options.onEmbed - called when the button of the "not embedded" state is pressed, or when
 *   that state finds the job already running, with the function that shows its progress; it resolves when the
 *   embed job ended, to the reason it failed or null.
 * @param {Function} [options.onClusters] - called when the Show clusters switch changes.
 * @param {Function} [options.onOpenGroup] - called with `{kind: "cluster", id}` to show a cluster in the gallery
 *   (a double click on a cluster, Enter on its button).
 * @param {AbortSignal} options.signal - aborting it stops the tools.
 * @returns {Object} the section: `element`, `clusters` (the list of the cluster buttons, which the tab puts in its
 *   side column), `m` (its state), `load()`, `repaint()`, `select(ids)` and `clearDraft()`.
 */
export function createMapSection(options) {
  const m = createState(options);
  buildParts(m);
  wireTools(m, m.canvas, options.signal);
  const observer = new ResizeObserver(() => resize(m));
  observer.observe(m.frame);
  observer.observe(document.body);  // what is above the map (the head, the checks) can grow after it is laid out
  options.signal.addEventListener("abort", () => observer.disconnect(), { once: true });
  window.addEventListener("resize", () => resize(m), { signal: options.signal });  // the height follows the window
  return { element: m.element, clusters: m.clusterList, m, load: () => load(m), repaint: () => repaint(m), select: (ids) => select(m, ids), clearDraft: () => clearDraft(m) };
}

/**
 * Make the state of the map.
 * @param {Object} options - the options of `createMapSection`.
 * @returns {Object} the state.
 */
function createState(options) {
  const home = homeView();
  const m = { ...options, data: null, view: home, fit: home, size: { width: 600, height: 600 }, tool: "click", heldTool: null, colorBy: "class", showClusters: clustersShown(options.project.id), selected: new Set(), draft: null, editing: null, handleHover: -1, gesture: null, legend: [], hover: -1, focusCluster: null, visibleRegions: new Set(), chosenRegions: new Set(), regions: [] };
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
 * Build the toolbar, the canvas with its zoom buttons, the legend and the cluster list. The keys of the map work
 * only while the canvas has the focus.
 * @param {Object} m - the map state.
 */
function buildParts(m) {
  m.keys = el("p", { class: "sr-only", id: "cur-map-keys", text: t("ui.curation.map.keys") });
  m.canvas = el("canvas", { class: "cur-canvas", tabindex: "0", role: "application", "aria-describedby": "cur-map-keys" });
  m.tipImage = el("img", { alt: "" });  // an empty square until the pointer rests: the tip keeps its size
  m.tipName = el("span");
  m.tip = el("div", { class: "cur-tip", hidden: true }, m.tipImage, m.tipName);
  m.tipTimer = 0;
  m.zoom = el("div");  // the zoom controls take its place in paintTexts
  m.frame = el("div", { class: "cur-map-frame" }, m.canvas, m.keys, m.tip, m.zoom);
  m.toolbar = el("div", { class: "cur-map-tools", role: "toolbar" });
  m.legendList = el("ul", { class: "cur-legend" });
  m.clusterList = el("ul", { class: "cur-clusters" });
  m.message = el("div", { class: "muted cur-map-message", hidden: true });
  m.clustersNote = el("p", { class: "muted cur-clusters-note", hidden: true });
  // hidden until the map is read: no toolbar over an empty frame first
  m.element = el("section", { class: "cur-map", hidden: true }, m.toolbar, m.message, m.frame, m.clustersNote, m.legendList);
  paintTexts(m);
  m.canvas.addEventListener("keydown", (event) => (event.key === "Escape" ? escape(m) : mapKeyDown(m, event)));
  m.canvas.addEventListener("keyup", (event) => mapKeyUp(m, event));
  m.clusterList.addEventListener("keydown", (event) => clusterKey(m, event));
}

/**
 * Write the fixed texts of the map in the language now in use: the toolbar and the zoom controls are built again,
 * the names of the map, the toolbar and the cluster list and the note of hidden clusters are written again. It
 * does nothing when the language has not changed since the last time.
 * @param {Object} m - the map state.
 */
function paintTexts(m) {
  if (m.language === currentLanguage()) {
    return;
  }
  m.language = currentLanguage();
  buildToolbar(m, { install: () => askInstall(m), recompute: () => update(m), cluster: (choice) => update(m, () => setClustering(m.project.id, choice), choice) });
  const zoom = buildZoomControls(m);
  m.zoom.replaceWith(zoom);
  m.zoom = zoom;
  m.toolbar.setAttribute("aria-label", t("ui.curation.map.toolbar"));
  m.clusterList.setAttribute("aria-label", t("ui.curation.map.clusters"));
  m.clustersNote.textContent = t("ui.curation.map.clusters_hidden");
  m.element.setAttribute("aria-label", t("ui.curation.map.title"));
}

/**
 * Answer Esc on the map or in the cluster list: an open list of keys closes first, then a draft shape is thrown
 * away, else the selection clears.
 * @param {Object} m - the map state.
 */
function escape(m) {
  if (m.shortcuts.isOpen()) {
    m.shortcuts.close(false);
    return;
  }
  if (m.draft !== null) {
    clearDraft(m);
    return;
  }
  pick(m, [], false);
}

/**
 * Move between the cluster buttons with the arrow keys, Home and End, show a cluster in the gallery with Enter,
 * and clear the selection with Esc.
 * @param {Object} m - the map state.
 * @param {KeyboardEvent} event - the key pressed.
 */
function clusterKey(m, event) {
  if (event.key === "Escape") {
    event.preventDefault();
    escape(m);
    return;
  }
  const chip = event.target.closest("[data-cluster]");
  if (event.key === "Enter" && chip) {
    event.preventDefault();  // Enter shows the cluster in the gallery; a click or Space selects it
    m.onOpenGroup?.({ kind: "cluster", id: Number(chip.dataset.cluster) });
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
  refit(m);
  repaint(m);
}

/**
 * Fit the view to the points again while the person has not moved it (a pan or a zoom makes a new view), so the
 * map opens on its points and follows a new scope or a new canvas size.
 * @param {Object} m - the map state (`view`, `fit`, `data`, `size`).
 */
function refit(m) {
  if (m.view === m.fit) {
    m.fit = fittedView(m.data, m.size);
    m.view = m.fit;
  }
}

/**
 * Draw the toolbar, the message, the canvas, the legend and the cluster list. A phone has Select only.
 * @param {Object} m - the map state.
 */
function repaint(m) {
  const ready = m.data?.ready === true && m.data.count > 0;  // a scope with no embedded image has no map either
  paintTexts(m);
  m.regions = m.getRegions();
  if (window.matchMedia(NARROW).matches && m.gesture === null) {
    m.tool = "click";
  }
  m.canvas.style.touchAction = m.tool === "click" ? "pan-y" : "none";
  m.element.hidden = !m.data;  // nothing until the first answer
  m.frame.hidden = !ready;
  m.toolbar.hidden = !ready;  // the tools work on points: none before the map is read
  m.message.hidden = ready && !isPartial(m.data);
  paintMessage(m);
  syncToolbar(m);
  m.clustersNote.hidden = !ready || m.showClusters;
  m.clusterList.hidden = !m.showClusters;
  if (!ready) {
    m.legendList.replaceChildren();
    m.clusterList.replaceChildren();
    return;
  }
  m.keys.textContent = t("ui.curation.map.keys");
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
    m.message.replaceChildren(embedBlock(m.onEmbed, m.project.id));
  } else if (m.data?.ready && m.data.count === 0 && m.data.total > 0) {
    m.message.replaceChildren(embedBlock(m.onEmbed, m.project.id, "ui.curation.map.scope_empty"));
  } else if (isPartial(m.data)) {
    m.message.replaceChildren(partialBlock(m.onEmbed, m.project.id, m.data));
  } else {
    m.message.textContent = messageFor(m.data);
  }
}

/**
 * Tell if the map leaves out some images of its scope because they have no embedding yet.
 * @param {Object|null} data - the map answer.
 * @returns {boolean} true when some, but not all, of the images of the scope are on the map.
 */
function isPartial(data) {
  return data?.ready === true && data.count > 0 && data.total > data.count;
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
  if (data.ready) {
    return data.count === 0 ? t("ui.curation.map.scope_none") : "";
  }
  return t("ui.curation.not_embedded");
}

/**
 * Ask for the consent to install the better layout, naming the licence and the purpose.
 * @param {Object} m - the map state.
 */
function askInstall(m) {
  const failure = el("p", { class: "field-error", role: "alert" });
  openDialog({
    title: t("ui.curation.map.install_title"),
    body: el(
      "div",
      { class: "form" },
      el("p", { text: t("ui.curation.map.install_body") }),
      el("p", { text: t("ui.curation.map.install_unlocks") }),
      el("p", { class: "muted", text: t("ui.curation.map.install_licence") }),
      failure,
    ),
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
    showToast(t("ui.curation.map.installing"));
    const done = await pollJob(job.id, () => {}, m.signal);
    if (m.signal.aborted) {
      return false;
    }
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
 * Run the map job (it uses UMAP when installed) and read the map again. While it runs, the Map options show the
 * clustering asked for and say that the map is being updated.
 * @param {Object} m - the map state.
 * @param {Function} [start] - queues the job (by default the map job as it is; a new clustering method queues it too).
 * @param {{method: string, k: number|null}|null} [choice] - the clustering asked for, or null for the map as it is.
 * @returns {Promise<void>} resolves when drawn.
 */
async function update(m, start = () => startMap(m.project.id), choice = null) {
  try {
    const job = await start();
    m.updating = true;
    if (choice !== null && m.data?.clustering) {
      m.data.clustering = { ...m.data.clustering, chosen: choice };
    }
    refreshOptions(m);
    showToast(t("ui.curation.map.updating"));
    await pollJob(job.id, () => {}, m.signal);
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    showToast(errorText(error), { kind: "error" });
    return;
  } finally {
    m.updating = false;
    refreshOptions(m);
  }
  if (!m.signal.aborted) {
    await load(m);
    refreshOptions(m);
  }
}

/**
 * Draw the legend of the colours: a dot per colour, a ring for the images kept to measure.
 * @param {Object} m - the map state.
 */
function paintLegend(m) {
  m.legendList.replaceChildren(...m.legend.map((item) => el("li", {}, el("span", { class: item.hollow ? "cur-swatch is-hollow" : "cur-swatch", style: `--swatch:${item.color}` }), el("span", { text: item.text }))));
}

/**
 * Give the name of a cluster in the list: its number and size, and the main class of its taught images with
 * its share among them ("mostly" only above half, else "largest class"), or "every taught one" when they all have it (the images kept to measure stay blind).
 * @param {{id: number, size: number, class: string|null, share: number|null}} cluster - a cluster of the map.
 * @returns {string} the translated name.
 */
export function clusterText(cluster) {
  const base = { id: cluster.id + 1, count: cluster.size };
  if (cluster.class === null) {
    return t("ui.curation.map.cluster_plain", base);
  }
  if ((cluster.share ?? 0) >= 1) {
    return t("ui.curation.map.cluster_all", { ...base, name: cluster.class });
  }
  const share = Math.round((cluster.share ?? 0) * 100);
  return t(share > 50 ? "ui.curation.map.cluster_mostly" : "ui.curation.map.cluster_largest", { ...base, name: cluster.class, share });
}

/**
 * Draw the cluster list: one button per cluster, the way to select a cluster without a pointer.
 * @param {Object} m - the map state.
 */
function paintClusters(m) {
  m.clusterList.replaceChildren(
    ...m.data.clusters.map((cluster) => {
      const text = clusterText(cluster);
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
 * Ask for the thumbnail of the point under the pointer once the pointer rests on it: a pointer that sweeps over
 * thousands of points asks for none of the ones it only passes.
 * @param {Object} m - the map state.
 * @param {string} id - the image of the point.
 */
function sampleThumb(m, id) {
  window.clearTimeout(m.tipTimer);
  m.tipImage.removeAttribute("src");
  m.tipTimer = window.setTimeout(() => {
    m.tipImage.src = `/api/images/${id}/thumb`;
  }, TIP_REST_MS);
}

/**
 * Show the name of the point under the pointer at once and its thumbnail when the pointer rests; the tip follows the
 * pointer, 16 px away.
 * @param {Object} m - the map state.
 * @param {number} index - the point, or -1.
 * @param {number} px - canvas x.
 * @param {number} py - canvas y.
 */
function hover(m, index, px, py) {
  if (index !== m.hover) {
    m.hover = index;
    m.tip.hidden = index < 0;
    window.clearTimeout(m.tipTimer);
    if (index >= 0) {
      m.tipName.textContent = m.data.ids[index];
      sampleThumb(m, m.data.ids[index]);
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
 * Give the px of the page above the frame of the map (from the top of the page, whatever the scroll) and under it
 * (the rest of the map card and a gap), which the frame leaves to the window.
 * @param {Object} m - the map state.
 * @returns {number} the px.
 */
function roomAround(m) {
  const frame = m.frame.getBoundingClientRect();
  const card = m.element.getBoundingClientRect();
  return frame.top + window.scrollY + (card.bottom - frame.bottom) + FILL_GAP;
}

/**
 * Fit the canvas to its frame (nothing is drawn again when its size did not change).
 * @param {Object} m - the map state.
 */
function resize(m) {
  const width = m.frame.clientWidth;
  const height = width > 0 ? mapHeight(width, { width: window.innerWidth, height: window.innerHeight }, roomAround(m)) : 0;
  if (width > 0 && (width !== m.size.width || height !== m.size.height || !m.canvas.style.blockSize)) {
    m.size = { width, height };
    m.canvas.style.inlineSize = `${m.size.width}px`;
    m.canvas.style.blockSize = `${m.size.height}px`;
    refit(m);
    if (m.data?.ready === true) {
      renderMap(m);
    }
  }
}
