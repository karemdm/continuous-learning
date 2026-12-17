/**
 * The type switcher of the project bar: one button per annotation type of the project, to choose the type the
 * Data, Label and project pages work on. It is hidden while the project has fewer than two types (only
 * classification exists now), so nothing changes for a project with one type.
 * @module components/type-switcher
 */

import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { chooseType } from "../shell/types.js";

/**
 * Tell whether the switcher is needed.
 * @param {Array<{id: string}>} types - the types of the project.
 * @returns {boolean} true for two or more types.
 */
export function needsSwitcher(types) {
  return types.length >= 2;
}

/**
 * Choose a type, unless it is the one in use.
 * @param {string} projectId - the project.
 * @param {string} id - the type the person pressed.
 * @param {string} current - the id of the type in use.
 * @param {Function} onChange - called with the type id after the person chose another one.
 */
function pickType(projectId, id, current, onChange) {
  if (id !== current) {
    chooseType(projectId, id);
    onChange(id);
  }
}

/**
 * Build the switcher.
 * @param {Object} options - how it works.
 * @param {string} options.projectId - the project (the choice is remembered for it in this browser).
 * @param {Array<{id: string}>} options.types - the types of the project.
 * @param {string} options.current - the id of the type in use.
 * @param {Function} options.onChange - called with the type id after the person chose another one.
 * @returns {HTMLElement} the group of buttons; `hidden` while the project has one type.
 */
export function createTypeSwitcher({ projectId, types, current, onChange }) {
  const element = el("div", { class: "chips type-switcher", role: "group", "aria-label": t("ui.type.switch"), hidden: !needsSwitcher(types) });
  for (const item of types) {
    element.append(
      el("button", {
        type: "button",
        class: "chip",
        "data-type": item.id,
        "aria-pressed": String(item.id === current),
        text: t(`ui.type.${item.id}.chip`),
        onclick: () => pickType(projectId, item.id, current, onChange),
      }),
    );
  }
  return element;
}
