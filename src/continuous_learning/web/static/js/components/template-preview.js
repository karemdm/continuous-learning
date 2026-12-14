/**
 * What a template (or the classes of another project) holds, shown before anything is created or saved: the
 * annotation types, each with its classes as small swatches and names. Never images or labels.
 * @module components/template-preview
 */

import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { classChip } from "./class-chip.js";

/**
 * Build the preview of a template.
 * @param {{types: string[], classes: Array<{name: string, color: string, type: string}>, description?: string}} template - the
 *   template, or the draft of a project, as the API gives it.
 * @returns {HTMLElement} the preview.
 */
export function templatePreview(template) {
  const box = el("div", { class: "template-preview" });
  if (template.description) {
    box.append(el("p", { class: "muted", text: template.description }));
  }
  for (const type of template.types) {
    const own = template.classes.filter((item) => item.type === type);
    const list = el("ul", { class: "class-chips template-classes" });
    for (const item of own) {
      list.append(el("li", {}, classChip(item)));
    }
    box.append(
      el(
        "section",
        { class: "template-type" },
        el("h4", { class: "template-type-title", text: t(`ui.type.${type}.chip`) }),
        own.length === 0 ? el("p", { class: "muted", text: t("ui.template.no_classes") }) : list,
      ),
    );
  }
  return box;
}
