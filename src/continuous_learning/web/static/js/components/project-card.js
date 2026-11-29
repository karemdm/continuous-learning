/**
 * The card of a project in the Projects list: a stripe with the class colours, the name, the description,
 * the annotation types, the classes as coloured chips, the dates and the actions.
 * @module components/project-card
 */

import { el } from "../shell/dom.js";
import { formatDate } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { classChip } from "./class-chip.js";
import { createMenu } from "./menu.js";

const MAX_CHIPS = 8;

/**
 * Build the colour stripe at the top of a card (one segment per class, in order).
 * @param {Array<{color: string}>} classes - the classes of the project.
 * @returns {HTMLElement} the stripe (decoration only).
 */
function stripe(classes) {
  const segments = classes.length
    ? classes.map((item) => el("span", { class: "stripe-segment", style: `--c: ${item.color}` }))
    : [el("span", { class: "stripe-segment is-empty" })];
  return el("div", { class: "project-stripe", "aria-hidden": "true" }, ...segments);
}

/**
 * Build the card of a project.
 * @param {Object} project - the project as the API gave it, with its `typeList` and `classes` (see `withTypes`).
 * @param {Object} actions - what the buttons do; each takes the project.
 * @param {Function} actions.open - open the project page.
 * @param {Function} actions.rename - open the dialog to rename it.
 * @param {Function} actions.describe - open the dialog to edit the description.
 * @param {Function} actions.remove - open the confirmation to delete it.
 * @returns {HTMLElement} the card.
 */
export function projectCard(project, actions) {
  const count = project.classes.length;
  const chips = el("ul", { class: "class-chips", "aria-label": t("ui.project.classes.title") });
  for (const item of project.classes.slice(0, MAX_CHIPS)) {
    chips.append(el("li", {}, classChip(item)));
  }
  if (count > MAX_CHIPS) {
    chips.append(el("li", {}, el("span", { class: "chip", text: t("ui.project.classes.more", { count: count - MAX_CHIPS }) })));
  }

  const menu = createMenu({
    label: t("ui.project.actions", { name: project.name }),
    items: [
      { label: t("ui.project.menu.open"), icon: "open", onSelect: () => actions.open(project) },
      { label: t("ui.project.menu.rename"), icon: "edit", onSelect: () => actions.rename(project) },
      { label: t("ui.project.menu.describe"), icon: "tasks", onSelect: () => actions.describe(project) },
      { label: t("ui.project.menu.delete"), icon: "trash", danger: true, onSelect: () => actions.remove(project) },
    ],
  });

  return el(
    "article",
    { class: "project-card", "data-project": project.id, tabindex: "-1" },
    stripe(project.classes),
    el(
      "div",
      { class: "project-card-body" },
      el(
        "header",
        { class: "project-card-head" },
        el("span", { class: "project-icon", "aria-hidden": "true" }, icon("folder")),
        el("h2", { class: "project-name" }, el("a", { href: `#/projects/${project.id}`, text: project.name })),
        menu,
      ),
      project.description ? el("p", { class: "project-desc", text: project.description }) : null,
      el(
        "div",
        { class: "chips" },
        ...project.typeList.map((type) => el("span", { class: "chip chip-task", text: t(`ui.type.${type.id}.chip`) })),
        el("span", { class: "chip", text: t("ui.project.classes.count", { count }) }),
      ),
      count ? chips : null,
      el(
        "p",
        { class: "muted project-dates" },
        t("ui.project.created", { date: formatDate(project.created) }),
        el("br"),
        t("ui.project.updated", { date: formatDate(project.updated) }),
      ),
    ),
    el(
      "footer",
      { class: "project-card-foot" },
      el("a", { class: "btn btn-primary", href: `#/projects/${project.id}` }, icon("open"), t("ui.project.open")),
    ),
  );
}
