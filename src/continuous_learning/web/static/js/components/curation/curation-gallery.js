/**
 * The full-screen gallery of Curation: the images of a cluster, a region or the selection shown large, over the
 * map. The head names the group and its size, has the role split as filter chips (Taught, Kept to measure,
 * Unlabeled), the **Show labels** switch of the grid of Data, the sizes S M L and **Back**; the body is the image grid,
 * whose thumbnails draw the boxes and shapes as in Data, a suggestion dashed (a click or Enter opens the
 * lightbox, every image starts ticked and Space takes one out or puts it back, the arrows, Home, End, PgUp and PgDn
 * move); the bottom is the same action bar as the map, acting on the ticked images. `[` and `]` go to the previous and next group; Esc closes and gives the focus back to the chip or region
 * of the group shown.
 * @module components/curation/curation-gallery
 */

import { closeAndClean } from "../../shell/dialog.js";
import { el } from "../../shell/dom.js";
import { icon } from "../../shell/icons.js";
import { t } from "../../shell/i18n.js";
import { createOutlines } from "../grid/grid-outlines.js";
import { createImageGrid } from "../image-grid.js";
import { createActionBar } from "./curation-actions.js";
import { decorateFinding } from "./curation-findings-view.js";
import { ROLE_ORDER } from "./curation-text.js";
import { viewImage } from "./curation-viewer.js";

/** The sizes of the thumbnails (rem): S, M and L; L is the default. */
const GALLERY_SIZES = { s: 7, m: 10, l: 14 };

/** The texts of the size buttons: the letter shown and the name read. */
const SIZE_TEXTS = {
  s: ["ui.data.size.s", "ui.curation.gallery.size_s_name"],
  m: ["ui.data.size.m", "ui.curation.gallery.size_m_name"],
  l: ["ui.data.size.l", "ui.curation.gallery.size_l_name"],
};

/** The text of each role chip: the chip filters the images list by the role and shows its count of the summary. */
const ROLE_CHIPS = {
  taught: "ui.curation.gallery.taught",
  measure: "ui.curation.gallery.measure",
  in_progress: "ui.curation.gallery.in_progress",
  unlabeled: "ui.curation.gallery.unlabeled",
};

/**
 * Give the group one step away in the list of groups of its kind (the clusters of the map, or the regions).
 * @param {Array<string|number>} ids - the ids of the groups of that kind, in order.
 * @param {string|number} current - the id of the group shown.
 * @param {number} delta - -1 for the previous group, 1 for the next one.
 * @returns {string|number|null} the id of that group, or null at either end (or for an unknown group).
 */
export function stepGroup(ids, current, delta) {
  const at = ids.indexOf(current);
  if (at < 0) {
    return null;
  }
  return ids[at + delta] ?? null;
}

/**
 * Give the ids of the groups of a kind.
 * @param {Object} s - the state of the tab.
 * @param {string} kind - `cluster` or `region`.
 * @returns {Array<string|number>} the ids, in the order of the map's list or the Regions panel.
 */
function groupIds(s, kind) {
  return kind === "cluster" ? (s.map.m.data?.clusters ?? []).map((cluster) => cluster.id) : s.regions.map((region) => region.id);
}

/**
 * Build the head: the title, the previous and next group, the role chips, the switch of the outlines (a type of
 * objects only), the sizes and Back.
 * @param {Object} s - the state of the tab.
 * @param {Object} g - the state of the gallery.
 */
function buildHead(s, g) {
  g.title = el("h2", { class: "cur-gallery-title", id: "cur-gallery-title" });
  g.previous = el("button", { type: "button", class: "btn btn-icon btn-secondary", "aria-label": t("ui.curation.gallery.previous"), title: t("ui.curation.gallery.previous"), "aria-keyshortcuts": "[", onclick: () => step(s, g, -1) }, icon("back"));
  g.next = el("button", { type: "button", class: "btn btn-icon btn-secondary", "aria-label": t("ui.curation.gallery.next"), title: t("ui.curation.gallery.next"), "aria-keyshortcuts": "]", onclick: () => step(s, g, 1) }, icon("open"));
  g.chips = el("div", { class: "cur-gallery-chips", role: "group", "aria-label": t("ui.curation.gallery.roles") });
  const sizes = Object.entries(GALLERY_SIZES).map(([name, rem]) => el("button", { type: "button", class: "btn btn-secondary btn-sm", "data-size": name, text: t(SIZE_TEXTS[name][0]), "aria-label": t(SIZE_TEXTS[name][1]), "aria-pressed": String(name === "l"), onclick: () => setSize(g, name) }));
  g.sizes = el("div", { class: "cur-gallery-sizes", role: "group", "aria-label": t("ui.curation.gallery.size") }, ...sizes);
  const back = el("button", { type: "button", class: "btn btn-secondary", onclick: () => g.close() }, icon("back"), el("span", { text: t("ui.curation.gallery.back") }));
  const outlines = g.outlines.button ? [g.outlines.button] : [];
  g.head = el("div", { class: "cur-gallery-head" }, el("div", { class: "cur-gallery-name" }, g.previous, g.title, g.next), g.chips, ...outlines, g.sizes, back);
}

/**
 * Draw the marks of a finding and the outlines of the objects on a thumbnail of the gallery.
 * @param {Object} s - the state of the tab.
 * @param {Object} g - the state of the gallery.
 * @param {HTMLElement} cell - the thumbnail.
 * @param {Object} image - its image.
 */
function decorateTile(s, g, cell, image) {
  decorateFinding(s, cell, image);
  g.outlines.decorate(cell, image);
}

/**
 * Give the thumbnails a size and mark its button.
 * @param {Object} g - the state of the gallery.
 * @param {string} name - `s`, `m` or `l`.
 */
function setSize(g, name) {
  g.grid.setSize(GALLERY_SIZES[name]);
  for (const button of g.sizes.querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(button.dataset.size === name));
  }
}

/**
 * Draw the head for the group shown: its name and size, the role chips with their counts, and whether a
 * previous or next group exists (the arrows are hidden for a selection, which is no group of a list).
 * @param {Object} s - the state of the tab.
 * @param {Object} g - the state of the gallery.
 */
function paintHead(s, g) {
  const count = s.ids.length;
  g.title.textContent = t("ui.curation.gallery.title", { source: s.source || t("ui.curation.gallery.selection"), count });
  const summary = s.summary ?? {};
  g.chips.replaceChildren(
    ...ROLE_ORDER.map((role) => el("button", { type: "button", class: "btn btn-secondary btn-sm cur-gallery-chip", text: t(ROLE_CHIPS[role], { count: summary[role] ?? 0 }), "aria-pressed": String(g.role === role), disabled: !summary[role], onclick: () => filterRole(s, g, role) })),
  );
  const ids = g.group ? groupIds(s, g.group.kind) : [];
  g.previous.hidden = g.next.hidden = ids.length < 2;  // a selection or a lone group has no other group to go to
  g.previous.disabled = !g.group || stepGroup(ids, g.group.id, -1) === null;
  g.next.disabled = !g.group || stepGroup(ids, g.group.id, 1) === null;
}

/**
 * Show only the images of a role (pressing the chip again shows them all).
 * @param {Object} s - the state of the tab.
 * @param {Object} g - the state of the gallery.
 * @param {string} role - `taught`, `measure`, `in_progress` or `unlabeled`.
 */
function filterRole(s, g, role) {
  g.role = g.role === role ? null : role;
  fillGrid(s, g);
  paintHead(s, g);
}

/**
 * Show the images of the selection in the grid (with the role chosen), all of them ticked: the bar acts on the
 * ticked images, so Space takes one out of the group or puts it back.
 * @param {Object} s - the state of the tab.
 * @param {Object} g - the state of the gallery.
 * @returns {Promise<void>} resolves when the first page is shown.
 */
async function fillGrid(s, g) {
  const scope = { type: s.project.type, ids: s.ids.join(",") };
  if (g.role !== null) {
    scope.role = g.role;
  }
  const loading = g.grid.setScope(scope);
  if (g.role === null) {
    g.grid.selectAll(s.ids);  // the whole group, pages not loaded yet included
  }
  await loading;
  if (g.role !== null) {
    g.grid.selectAll();  // the images of the role shown
  }
}

/**
 * Show the previous or the next group of the same kind.
 * @param {Object} s - the state of the tab.
 * @param {Object} g - the state of the gallery.
 * @param {number} delta - -1 or 1.
 * @returns {Promise<void>} resolves when the new group is shown.
 */
async function step(s, g, delta) {
  if (!g.group) {
    return;
  }
  const id = stepGroup(groupIds(s, g.group.kind), g.group.id, delta);
  if (id === null) {
    return;
  }
  g.group = { kind: g.group.kind, id };
  g.role = null;
  await g.hooks.selectGroup(g.group);
  paintHead(s, g);
  await fillGrid(s, g);
  g.grid.focusIndex(0);
}

/**
 * Answer the keys of the gallery: `[` and `]` change the group; Esc clears the selection and goes back to the
 * map, as the × of the bar does (a menu open in the bar takes its own Esc first).
 * @param {Object} s - the state of the tab.
 * @param {Object} g - the state of the gallery.
 * @param {KeyboardEvent} event - the key.
 */
export function onKey(s, g, event) {
  if (event.key === "Escape" && !event.defaultPrevented) {
    event.preventDefault();
    clearAndClose(g);
    return;
  }
  if (event.target.closest("input, textarea, select") || !(event.key === "[" || event.key === "]")) {
    return;
  }
  event.preventDefault();
  step(s, g, event.key === "[" ? -1 : 1);
}

/**
 * Give the focus back to the chip or region of the group shown when the map is on screen (the Map tab), else to what
 * opened the gallery (in Curation the cluster buttons and the regions are hidden with the map).
 * @param {Object} s - the state of the tab.
 * @param {Object} g - the state of the gallery.
 */
function giveFocusBack(s, g) {
  const selector = !g.group || s.mapRow?.hidden ? null : g.group.kind === "cluster" ? `.cur-clusters [data-cluster="${g.group.id}"]` : `.cur-region[data-region="${g.group.id}"] input[type="checkbox"]`;
  const target = (selector && s.element.querySelector(selector)) || g.opener;
  target?.focus?.();
}

/**
 * Close the gallery: stop its grid, show the selection again under the map and give the focus back.
 * @param {Object} s - the state of the tab.
 * @param {Object} g - the state of the gallery.
 */
function closed(s, g) {
  g.controller.abort();
  s.gallery = null;
  g.hooks.closed();
  giveFocusBack(s, g);
}

/**
 * Read the tab again after an action of the bar, then the gallery.
 * @param {Object} s - the state of the tab.
 * @param {Object} g - the state of the gallery.
 * @returns {Promise<void>} resolves when drawn again.
 */
async function reloadGallery(s, g) {
  await g.hooks.reload();
  if (s.ids.length === 0) {
    g.close();
    return;
  }
  fillGrid(s, g);
  paintHead(s, g);
}

/**
 * Answer the × of the bar: close the gallery and clear the selection.
 * @param {Object} g - the state of the gallery.
 */
function clearAndClose(g) {
  g.close();
  g.hooks.clear();
}

/**
 * Open the gallery on the selection of the tab.
 * @param {Object} s - the state of the tab (its `ids`, `summary` and `source` are the group shown).
 * @param {Object} hooks - what the gallery needs from the tab: `selectGroup(group)` (selects a cluster or a
 *   region; resolves when read), `reload()` (reads the tab again after an action; resolves when read),
 *   `saveRegion()`, `clear()` (clears the selection) and `closed()`.
 * @param {{kind: string, id: string|number}|null} group - the cluster or region shown, or null for a selection
 *   that is neither (then `[` and `]` do nothing).
 * @returns {Object} the state of the gallery.
 */
export function openGallery(s, hooks, group) {
  const g = { hooks, group, role: null, opener: document.activeElement, controller: new AbortController() };
  g.grid = createImageGrid({ projectId: s.project.id, scope: { type: s.project.type }, classes: s.classes, signal: g.controller.signal, onChange: () => g.bar.paint(), onOpen: (index) => viewImage(s, g.grid, index), clickOpens: true, decorate: (cell, image) => decorateTile(s, g, cell, image) });
  g.outlines = createOutlines({ projectId: s.project.id, type: s.project.type, classes: s.classes, grid: g.grid.element });
  buildHead(s, g);
  g.grid.setSize(GALLERY_SIZES.l);
  const barHooks = { ids: () => g.grid.selectedIds(), grid: g.grid, saveRegion: hooks.saveRegion };
  g.bar = createActionBar(s, { ...barHooks, reload: () => reloadGallery(s, g), clear: () => clearAndClose(g) });
  g.dialog = el("dialog", { class: "cur-gallery", "aria-labelledby": "cur-gallery-title" }, g.head, el("div", { class: "cur-gallery-body" }, g.grid.element), el("div", { class: "cur-gallery-bar" }, g.bar.element));
  g.dialog.addEventListener("keydown", (event) => onKey(s, g, event));
  g.close = closeAndClean(g.dialog, () => closed(s, g));
  window.addEventListener("hashchange", g.close, { signal: g.controller.signal });  // another screen (Label) must not stay under the gallery
  document.body.append(g.dialog);
  g.dialog.showModal();
  paintHead(s, g);
  g.filled = fillGrid(s, g).then(() => g.grid.focusIndex(0));  // the keys of the gallery start on its first image
  s.gallery = g;
  return g;
}
