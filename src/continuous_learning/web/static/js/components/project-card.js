/**
 * The two ways to show a project in the Projects list: a table row (the default) and a tile. Both give the
 * name as a link with the id of the project (the one of the addresses and the command line), the annotation types
 * as tags with the colour and the icon of each type, the classes as plain swatches, the counts, the date and the
 * actions menu.
 * @module components/project-card
 */

import { el } from "../shell/dom.js";
import { formatDate, formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { labelableImages, labeledShort, labeledSummary } from "../shell/progress.js";
import { projectHref } from "../shell/routes.js";
import { CLASSIFICATION } from "../shell/types.js";
import { classSwatch, shownClassName } from "./class-chip.js";
import { createMenu } from "./menu.js";
import { projectCover } from "./project-cover.js";
import { TYPE_ICONS } from "./type-card.js";

const MAX_SWATCHES = 6;

/**
 * Count the images of a project that have a label in the type worked on.
 * @param {Object} project - the project with its `typeList` and `type` (see `withTypes`).
 * @returns {number} how many images are labeled.
 */
export function labeledCount(project) {
  return project.typeList.find((item) => item.id === project.type)?.labeled ?? 0;
}

/**
 * Tell how much of a project is labeled, in the words of Data and Overview (`labeledSummary`).
 * @param {Object} project - the project, with `images` (null when the count could not be read) and `references`.
 * @returns {string} for example "20 of 92 labeled (22%) · 40 kept to measure", "No images yet" or "–" when unknown.
 */
function labeledText(project) {
  if (project.images === null || project.images === undefined) {
    return "–";
  }
  if (project.images === 0) {
    return t("ui.projects.no_images_yet");
  }
  return labeledSummary(project.images, labeledCount(project), project.references ?? 0);
}

/**
 * Build the Labeled cell of a row: "72 of 74 (97%)" on one line (the column already says "labeled"); the whole
 * sentence, with the images kept to measure, is its tooltip.
 * @param {Object} project - the project, with `images` (null when the count could not be read) and `references`.
 * @returns {HTMLElement} the cell.
 */
function labeledCell(project) {
  const sentence = labeledText(project);
  if (!project.images || labelableImages(project.images, project.references ?? 0) === 0) {
    return el("td", { class: "num cell-labeled", text: sentence });
  }
  return el("td", { class: "num cell-labeled", title: sentence, text: labeledShort(project.images, labeledCount(project), project.references ?? 0) });
}

/**
 * Tell the images of a project and how many are labeled, for a tile, in the words of the list.
 * @param {Object} project - the project, with `images` (null when the count could not be read).
 * @returns {string} for example "132 images · 20 of 92 labeled (22%) · 40 kept to measure".
 */
function tileMeta(project) {
  if (project.images === 0) {
    return t("ui.projects.no_images_yet");
  }
  const images = project.images === null || project.images === undefined ? "–" : formatNumber(project.images);
  return t("ui.projects.tile_meta_split", { count: project.images ?? 0, images, summary: labeledText(project) });
}

/**
 * Build the actions menu of a project.
 * @param {Object} project - the project.
 * @param {Object} actions - what the items do; each takes the project.
 * @param {Function} actions.open - open the project page.
 * @param {Function} actions.edit - open the dialog to edit its name and description.
 * @param {Function} actions.changeType - open the dialog to change an annotation type (offered only while the
 *   project lacks a type and one of its types holds no work: otherwise nothing can change).
 * @param {Function} actions.exportArchive - open the dialog to export the whole project into one file.
 * @param {Function} actions.saveTemplate - open the dialog to save its classes and settings as a template.
 * @param {Function} actions.remove - open the confirmation to delete it.
 * @returns {HTMLElement} the menu.
 */
function projectMenu(project, actions) {
  const canChange = project.typeList.length < Object.keys(TYPE_ICONS).length && project.typeList.some((item) => item.changeable !== false);
  return createMenu({
    label: t("ui.project.actions", { name: project.name }),
    items: [
      { label: t("ui.project.menu.open"), icon: "open", onSelect: () => actions.open(project) },
      { label: t("ui.project.edit"), icon: "edit", onSelect: () => actions.edit(project) },
      ...(canChange ? [{ label: t("ui.project.menu.change_type"), icon: "sliders", onSelect: () => actions.changeType(project) }] : []),
      { label: t("ui.project.menu.save_template"), icon: "layers", onSelect: () => actions.saveTemplate(project) },
      { label: t("ui.project.menu.export_archive"), icon: "download", onSelect: () => actions.exportArchive(project) },
      { label: t("ui.project.menu.delete"), icon: "trash", danger: true, onSelect: () => actions.remove(project) },
    ],
  });
}

/**
 * Give the classes of every type of a project, so a project with several types never reads "no classes" because its
 * first type has none. Each type has its own classes, often with the same names (a detection and a segmentation
 * type of the same objects): a name is listed once, as the first type has it.
 * @param {Object} project - the project with its `typeList` and `classes`.
 * @returns {Array<{id: string, name: string, color: string}>} the classes, type by type, each name once.
 */
function allClasses(project) {
  const own = project.typeList.flatMap((type) => type.classes ?? []);
  const named = new Map();
  for (const item of own.length > 0 ? own : project.classes) {
    if (!named.has(item.name)) {
      named.set(item.name, item);
    }
  }
  return [...named.values()];
}

/**
 * Build the swatches of the classes of a project: a row of small squares (the names are in the title of each
 * one and read by assistive technology) followed by the number of classes.
 * @param {Object} project - the project with its `classes`.
 * @returns {HTMLElement} the group (a dash when there are no classes).
 */
function swatches(project) {
  const classes = allClasses(project);
  const count = classes.length;
  if (count === 0) {
    return el("span", { class: "muted", text: "–" });
  }
  const list = el("ul", { class: "class-swatches", "aria-label": t("ui.project.classes.title") });
  for (const item of classes.slice(0, MAX_SWATCHES)) {
    const name = shownClassName(item);
    list.append(el("li", { title: name }, classSwatch(item), el("span", { class: "sr-only", text: name })));
  }
  return el("span", { class: "class-summary" }, list, el("span", { class: "class-total", text: formatNumber(count) }));
}

/**
 * Name an annotation type of a project as the list shows it: a classification type whose images may have several
 * classes says so, as the command line does.
 * @param {Object} project - the project, with `multi_label`.
 * @param {Object} type - one of its types, with its `id`.
 * @returns {string} for example "Classification" or "Classification (multi-label)".
 */
function typeName(project, type) {
  const name = t(`ui.type.${type.id}.chip`);
  return type.id === CLASSIFICATION && project.multi_label === true ? `${name} (${t("ui.projects.multi_label")})` : name;
}

/**
 * Build the tags of the annotation types of a project: the colour and the icon of each type, and its name (the
 * type is never told by colour alone).
 * @param {Object} project - the project with its `typeList`.
 * @returns {HTMLElement[]} one tag per type.
 */
function typeTags(project) {
  return project.typeList.map((type) =>
    el("span", { class: "type-tag", "data-type": type.id }, icon(TYPE_ICONS[type.id] ?? "layers"), el("span", { text: typeName(project, type) })),
  );
}

/**
 * Build the id of a project, as the addresses and the command line know it.
 * @param {Object} project - the project.
 * @returns {HTMLElement} the small id.
 */
function projectId(project) {
  return el("span", { class: "project-id", text: project.id, title: t("ui.projects.id") });
}

/**
 * Build the row of a project in the table.
 * @param {Object} project - the project as the API gave it, with its `typeList`, `classes` and `images`.
 * @param {Object} actions - what the buttons do (see `projectMenu`).
 * @returns {HTMLElement} the `<tr>`.
 */
export function projectRow(project, actions) {
  const count = allClasses(project).length;
  const summary = el(
    "span",
    { class: "project-row-summary" },
    `${project.typeList.map((type) => typeName(project, type)).join(", ")} · ${t("ui.project.classes.count", { count })}`,
    el("br"),
    `${tileMeta(project)} · ${formatDate(project.updated)}`,
  );
  return el(
    "tr",
    { class: "project-row", "data-project": project.id, tabindex: "-1" },
    el(
      "th",
      { scope: "row", class: "project-row-name" },
      el("a", { class: "hit", href: projectHref(project.id), text: project.name }),
      projectId(project),
      project.description ? el("span", { class: "project-row-desc muted", text: project.description }) : null,
      summary,
    ),
    el("td", { class: "cell-type" }, el("span", { class: "cell-badges" }, ...typeTags(project))),
    el("td", { class: "cell-classes" }, swatches(project)),
    el("td", { class: "num cell-images", text: project.images === null ? "–" : formatNumber(project.images) }),
    labeledCell(project),
    el("td", { class: "cell-updated", text: formatDate(project.updated) }),
    el("td", { class: "col-actions" }, projectMenu(project, actions)),
  );
}

/**
 * Build the tile of a project: a cover of its images, then the name; the whole tile opens it (the name is a link
 * stretched over it).
 * @param {Object} project - the project as the API gave it, with its `typeList`, `classes` and `images`.
 * @param {Object} actions - what the buttons do (see `projectMenu`).
 * @returns {HTMLElement} the tile.
 */
export function projectCard(project, actions) {
  const count = allClasses(project).length;
  return el(
    "article",
    { class: "project-card", "data-project": project.id, tabindex: "-1" },
    projectCover(project),
    el(
      "header",
      { class: "project-card-head" },
      el("h2", { class: "project-name" }, el("a", { href: projectHref(project.id), text: project.name }), projectId(project)),
      projectMenu(project, actions),
    ),
    project.description ? el("p", { class: "project-desc", text: project.description }) : null,
    el("div", { class: "cell-badges" }, ...typeTags(project)),
    count ? swatches(project) : null,
    el(
      "p",
      { class: "muted project-dates" },
      `${tileMeta(project)}`,
      el("br"),
      t("ui.project.updated", { date: formatDate(project.updated) }),
    ),
  );
}
