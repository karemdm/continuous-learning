/**
 * The "Available components" list of the application Settings: the components no installed family covers yet, each
 * with the families that use it, its license and where it comes from, and an Install button (or the pointer to the
 * install guide when the environment is not the app's). Nothing here shows a size, a path or a command.
 * @module components/components-available
 */

import { el } from "../shell/dom.js";
import { localized, licenceName } from "../shell/families.js";
import { t } from "../shell/i18n.js";
import { createInstallBox } from "./install-extra.js";

/** The families shown in a line before "and N more". */
const SHOWN_FAMILIES = 3;

/**
 * Pick the components that are not installed, with the families that need each one.
 * @param {Object} env - the `ml` part of `GET /api/envs` (its `extras` are the installed components).
 * @param {Array<Object>} catalogue - the families of the catalogue.
 * @returns {Array<{extra: string, families: Array<Object>, missing: Object}>} one entry per component some family
 *   still needs (sorted by id): `families` are all its families, `missing` the first one that is not installed.
 */
export function availableComponents(env, catalogue) {
  const installed = new Set(env.extras.map((extra) => extra.id));
  const found = new Map();
  for (const family of catalogue) {
    if (family.extra && !installed.has(family.extra)) {
      found.set(family.extra, [...(found.get(family.extra) ?? []), family]);
    }
  }
  return [...found]
    .map(([extra, families]) => ({ extra, families, missing: families.find((family) => family.status === "needs_extra") }))
    .filter((item) => item.missing)
    .sort((a, b) => a.extra.localeCompare(b.extra));
}

/**
 * Say which families use a component, short.
 * @param {Array<Object>} families - the families of the component.
 * @returns {string} "Used by: A, B" or "Used by: A, B, C and 2 more".
 */
function usedBy(families) {
  const names = families.map((family) => localized(family.name));
  const shown = names.slice(0, SHOWN_FAMILIES).join(", ");
  return names.length > SHOWN_FAMILIES
    ? t("ui.components.used_by_more", { names: shown, count: names.length - SHOWN_FAMILIES })
    : t("ui.components.used_by", { names: shown });
}

/**
 * Say the license of a component as its families declare it, and where it comes from.
 * @param {Object} family - the first family of the component.
 * @returns {HTMLElement} the line: the license, "research use only" when so, and a link to the source.
 */
function licenceLine(family) {
  const licence = family.licence ?? {};
  const parts = [t("ui.components.licence", { licence: licenceName(licence.code) })];
  if (licence.research_only) {
    parts.push(t("ui.components.research_only"));
  }
  const line = el("span", { class: "muted", text: parts.join(" · ") });
  if (licence.source) {
    line.append(" · ", el("a", { href: licence.source, target: "_blank", rel: "noopener noreferrer", text: t("ui.components.source") }));
  }
  return line;
}

/**
 * Draw one component that is not installed.
 * @param {{extra: string, families: Array<Object>, missing: Object}} item - see `availableComponents`.
 * @param {Object} options - how it works.
 * @param {Function} options.nameOf - gives the name a person sees for a component.
 * @param {Function} options.reload - read everything again after an install.
 * @param {AbortSignal} options.signal - stops following a job when the page is left.
 * @returns {HTMLElement} the `<li>`.
 */
function availableRow(item, { nameOf, reload, signal }) {
  return el(
    "li",
    { class: "storage-row", "data-extra": item.extra, "data-available": "" },
    el("span", { class: "storage-name" }, el("span", { text: nameOf(item.extra) }), el("span", { class: "muted", text: usedBy(item.families) }), licenceLine(item.missing)),
    createInstallBox({ family: item.missing, onInstalled: reload, signal }),
  );
}

/**
 * Draw the components that are not installed.
 * @param {Object} env - the `ml` part of `GET /api/envs`.
 * @param {Array<Object>} catalogue - the families of the catalogue.
 * @param {Object} options - see `availableRow`.
 * @returns {HTMLElement|null} the section, or null when every component is installed.
 */
export function availableBlock(env, catalogue, options) {
  const items = availableComponents(env, catalogue);
  if (items.length === 0) {
    return null;
  }
  return el(
    "div",
    { class: "storage-block", "data-storage-block": "available" },
    el("div", { class: "storage-head" }, el("h3", { text: t("ui.components.available.title") })),
    el("p", { class: "muted", text: t("ui.components.available.help") }),
    el("ul", { class: "storage-list", "data-available-list": "" }, ...items.map((item) => availableRow(item, options))),
  );
}
