/**
 * The Regions panel of Curation: the draft being drawn (save or discard it), the saved regions with their count,
 * and the menu of each (show images, rename, colour, edit shape, redraw on the new layout, make a tag, delete).
 * A region is a saved selection: its images are fixed, its outline is only a view of them. On a phone the panel
 * lists and opens regions; drawing and reshaping are for desktop and tablet.
 * @module components/curation/curation-regions
 */

import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";
import { guarded } from "../../shell/in-flight.js";
import { createMenu } from "../menu.js";
import { applyEdit, defaultRegionName, makeTag, recolorRegion, redrawRegion, removeRegion, renameRegion, saveDraft } from "./regions-actions.js";
import { startEditing } from "./regions-edit.js";

const NARROW = "(max-width: 767px)";

/**
 * Create the panel.
 * @param {Object} s - the state of the tab (`regions`, `ids`, `draftIds`, `map`, `project`).
 * @param {Object} hooks - what the panel needs from the tab: `done()` (read the regions again), `show(ids)` (show
 *   images in the grid), `open(group)` (show a region in the gallery) and `repaint()` (draw the map and the panel
 *   again).
 * @returns {{element: HTMLElement, paint: Function}} the panel and the function that draws it.
 */
export function createRegionsPanel(s, hooks) {
  const element = el("section", { class: "cur-regions" });
  return { element, paint: () => paintPanel(s, hooks, element) };
}

/**
 * Draw the whole panel.
 * @param {Object} s - the state of the tab.
 * @param {Object} hooks - the hooks of the tab.
 * @param {HTMLElement} element - the panel.
 */
function paintPanel(s, hooks, element) {
  const m = s.map.m;
  element.setAttribute("aria-label", t("ui.curation.region.title"));  // written again with the language
  const parts = [el("h3", { class: "cur-panel-title", text: t("ui.curation.region.title") }), el("p", { class: "muted", text: t(window.matchMedia(NARROW).matches ? "ui.curation.region.help_phone" : "ui.curation.region.help") }), el("p", { class: "muted", text: t("ui.curation.region.tag_hint") })];
  if (m.draft !== null && s.draftIds.length > 0) {
    parts.push(draftBar(s, hooks));
  } else if (m.editing !== null) {
    parts.push(editBar(s, hooks));
  }
  parts.push(listOf(s, hooks), excludedOf(s));
  element.replaceChildren(...parts.filter(Boolean));
}

/**
 * Draw the excluded images of the ticked regions: they stay listed with their state (the grid shows the active
 * ones only), so an exclusion never makes an image vanish from a region.
 * @param {Object} s - the state of the tab.
 * @returns {HTMLElement|null} the block, or null when no ticked region holds an excluded image.
 */
function excludedOf(s) {
  const chosen = s.regions.filter((region) => s.map.m.chosenRegions.has(region.id));
  const ids = [...new Set(chosen.flatMap((region) => region.excluded ?? []))];
  if (ids.length === 0) {
    return null;
  }
  const thumb = (id) => el("figure", { class: "cur-thumb is-excluded" }, el("img", { src: `/api/images/${id}/thumb`, alt: "", loading: "lazy", decoding: "async" }), el("figcaption", {}, el("span", { class: "cur-chip", text: t("ui.curation.region.excluded_state") })));
  return el("div", { class: "cur-region-excluded" }, el("p", { class: "muted", text: t("ui.curation.region.excluded_title", { count: ids.length }) }), el("div", { class: "cur-thumbs" }, ...ids.map(thumb)));
}

/**
 * Draw the bar that saves or discards the draft shape.
 * @param {Object} s - the state of the tab.
 * @param {Object} hooks - the hooks of the tab.
 * @returns {HTMLElement} the bar.
 */
function draftBar(s, hooks) {
  const name = el("input", { type: "text", class: "input", maxlength: "60", value: defaultRegionName(s), "aria-label": t("ui.curation.region.name") });
  const save = () => guarded(name, () => saveDraft(s, name.value, hooks.done));  // Enter or a double click saves once
  name.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      save();
    }
  });
  return el(
    "div",
    { class: "cur-draft" },
    el("p", { text: t("ui.curation.region.draft", { count: s.draftIds.length }) }),
    name,
    el("button", { type: "button", class: "btn btn-primary btn-sm", text: t("ui.curation.region.save"), onclick: save }),
    el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.curation.region.discard"), onclick: () => discard(s, hooks) }),
  );
}

/**
 * Throw the draft away.
 * @param {Object} s - the state of the tab.
 * @param {Object} hooks - the hooks of the tab.
 */
function discard(s, hooks) {
  s.draftIds = [];
  s.map.clearDraft();
  hooks.repaint();
}

/**
 * Draw the bar of a region being reshaped.
 * @param {Object} s - the state of the tab.
 * @param {Object} hooks - the hooks of the tab.
 * @returns {HTMLElement} the bar.
 */
function editBar(s, hooks) {
  const region = s.regions.find((item) => item.id === s.map.m.editing.regionId);
  return el(
    "div",
    { class: "cur-draft" },
    el("p", { text: t("ui.curation.region.editing", { name: region.name }) }),
    el("button", { type: "button", class: "btn btn-primary btn-sm", text: t("ui.curation.region.apply"), onclick: () => applyEdit(s, region, () => stopEditing(s, hooks, true)) }),
    el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.curation.region.cancel"), onclick: () => stopEditing(s, hooks, false) }),
  );
}

/**
 * Leave the edit mode.
 * @param {Object} s - the state of the tab.
 * @param {Object} hooks - the hooks of the tab.
 * @param {boolean} changed - whether the regions changed on the server (read them again).
 */
function stopEditing(s, hooks, changed) {
  s.map.m.editing = null;
  if (changed) {
    hooks.done();
  } else {
    hooks.repaint();
  }
}

/**
 * Draw the list of saved regions.
 * @param {Object} s - the state of the tab.
 * @param {Object} hooks - the hooks of the tab.
 * @returns {HTMLElement} the list, or a sentence when there is none.
 */
function listOf(s, hooks) {
  if (s.regions.length === 0) {
    return el("p", { class: "muted", text: t("ui.curation.region.none") });
  }
  return el("ul", { class: "cur-region-list" }, ...s.regions.map((region) => rowOf(s, hooks, region)));
}

/**
 * Draw one region.
 * @param {Object} s - the state of the tab.
 * @param {Object} hooks - the hooks of the tab.
 * @param {Object} region - the region.
 * @returns {HTMLElement} the row.
 */
function rowOf(s, hooks, region) {
  const m = s.map.m;
  const chosen = m.chosenRegions.has(region.id);
  const box = el("input", { type: "checkbox", checked: chosen, "aria-label": t("ui.curation.region.show", { name: region.name }) });
  box.addEventListener("change", () => choose(s, hooks, region.id, box.checked));
  box.addEventListener("keydown", (event) => openOnEnter(hooks, region, event));
  const colour = el("input", { type: "color", value: region.color, class: "cur-region-color", "aria-label": t("ui.curation.region.colour") });
  colour.addEventListener("change", () => recolorRegion(s, region, colour.value, hooks.done));
  const note = region.fresh ? null : el("span", { class: "muted cur-region-old", text: t("ui.curation.region.older") });
  const tag = region.tag ? el("span", { class: "muted cur-region-old", text: t("ui.curation.region.tag_line", { name: region.tag }) }) : null;
  const excluded = region.excluded?.length ? `, ${t("ui.curation.region.excluded_n", { count: region.excluded.length })}` : "";
  return el(
    "li",
    { class: "cur-region", "data-region": region.id },
    el("label", { class: "cur-region-check" }, box),
    colour,
    el("span", { class: "cur-region-name" }, el("span", { text: region.name }), note, tag),
    el("span", { class: "cur-region-count", text: `${t("ui.curation.region.count", { count: region.count })}${excluded}` }),
    createMenu({ label: t("ui.curation.region.menu", { name: region.name }), items: menuItems(s, hooks, region) }),
  );
}

/**
 * Show a region in the gallery when Enter is pressed on its row (Space ticks it).
 * @param {Object} hooks - the hooks of the tab (`open(group)`).
 * @param {Object} region - the region.
 * @param {KeyboardEvent} event - the key.
 */
function openOnEnter(hooks, region, event) {
  if (event.key === "Enter") {
    event.preventDefault();
    hooks.open({ kind: "region", id: region.id });
  }
}

/**
 * Give the items of the menu of a region.
 * @param {Object} s - the state of the tab.
 * @param {Object} hooks - the hooks of the tab.
 * @param {Object} region - the region.
 * @returns {Array<{label: string, icon: string, onSelect: Function, danger?: boolean}>} the items.
 */
function menuItems(s, hooks, region) {
  const drawing = !window.matchMedia(NARROW).matches;
  const items = [
    { label: t("ui.curation.region.show_images"), icon: "image", onSelect: () => hooks.open({ kind: "region", id: region.id }) },
    { label: t("ui.curation.region.rename"), icon: "edit", onSelect: () => renameRegion(s, region, hooks.done) },
  ];
  if (drawing) {
    items.push({ label: t("ui.curation.region.edit_shape"), icon: "polygon", onSelect: () => beginEditing(s, hooks, region) });
  }
  if (!region.fresh) {
    items.push({ label: t("ui.curation.region.redraw"), icon: "fit", onSelect: () => redrawRegion(s, region, hooks.done) });
  }
  items.push({ label: t("ui.curation.region.make_tag"), icon: "tag", onSelect: () => makeTag(s, region, hooks.done) });
  items.push({ label: t("ui.curation.region.delete"), icon: "trash", danger: true, onSelect: () => removeRegion(s, region, hooks.done) });
  return items;
}

/**
 * Show or hide the images of a region in the grid (several can be chosen: the grid shows their union).
 * @param {Object} s - the state of the tab.
 * @param {Object} hooks - the hooks of the tab.
 * @param {string} regionId - the region.
 * @param {boolean} on - whether it is chosen.
 */
function choose(s, hooks, regionId, on) {
  const m = s.map.m;
  m.chosenRegions[on ? "add" : "delete"](regionId);
  const chosen = s.regions.filter((region) => m.chosenRegions.has(region.id));
  const ids = chosen.flatMap((region) => region.ids);
  hooks.show([...new Set(ids)], chosen.map((region) => region.name).join(", "));
}

/**
 * Enter the edit mode of a region.
 * @param {Object} s - the state of the tab.
 * @param {Object} hooks - the hooks of the tab.
 * @param {Object} region - the region.
 */
function beginEditing(s, hooks, region) {
  const m = s.map.m;
  m.draft = null;
  s.draftIds = [];
  m.editing = startEditing(region, m);
  hooks.repaint();
}
