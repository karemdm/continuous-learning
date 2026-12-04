/**
 * "What the model does not know": the groups of similar "Don't know" images of the version that suggests, each with
 * a preview and three choices, and the alert "This batch looks different" for an import batch with many more
 * "Don't know" images than the others. **Create class** asks a name, makes the class and labels the group with it;
 * **Merge into a class** labels the group with a class picked in the class dialog; **Ignore** only leaves the group
 * out of this list (it can be shown again). Labelling is the same write as everywhere (`POST .../labels/bulk`, as a
 * person), so nothing becomes a label without a click. The text never shows a score or a path: the batch is named by
 * its folder.
 * @module components/unknown-panel
 */

import { ApiError, api, codeText } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { formatNumber, formatPercent } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { pushRecent } from "../shell/recent-classes.js";
import { showToast } from "../shell/toast.js";
import { typePath } from "../shell/types.js";
import { openClassDialog } from "./class-dialog.js";

const CHUNK = 3000;  // the most images the API takes for one ignore (and one cluster)

/**
 * Draw the alert of the batches that look different.
 * @param {Array<Object>} batches - the batches of the report.
 * @returns {HTMLElement|null} the alert, or null when no batch looks different.
 */
function batchAlert(batches) {
  const odd = batches.filter((item) => item.different);
  if (odd.length === 0) {
    return null;
  }
  const lines = odd.map((item) => el("li", { text: t("ui.unknown.batch_line", { name: item.batch, unknown: formatNumber(item.unknown), images: formatNumber(item.images), share: formatPercent(item.share), others: formatPercent(item.others) }) }));
  return el("div", { class: "unknown-alert", role: "status" }, el("strong", { text: t("ui.unknown.batch_title") }), el("ul", { class: "unknown-batches" }, ...lines), el("p", { class: "muted", text: t("ui.unknown.batch_help") }));
}

/**
 * Create the panel.
 * @param {Object} options - what it needs.
 * @param {{id: string, type: string, classes: Array<Object>}} options.project - the project and the type worked on.
 * @param {Function} [options.onLabeled] - called after a group was labelled (the page reads its numbers again).
 * @returns {{element: HTMLElement, refresh: Function}} the panel and a function that reads the report again.
 */
export function createUnknownPanel({ project, onLabeled = () => undefined }) {
  const base = typePath(project.id, project.type);
  const element = el("section", { class: "unknown", hidden: true, "aria-labelledby": "unknown-title" });
  let report = null;

  /**
   * Read the report again and draw it (what was shown stays when it cannot be read).
   * @returns {Promise<void>} resolves when it was drawn.
   */
  async function refresh() {
    try {
      report = await api(`${base}/unknown`, { quiet: true });
    } catch (error) {
      return;
    }
    paint();
  }

  /**
   * Label a group with a class, in chunks.
   * @param {Array<string>} ids - the images of the group.
   * @param {{id: string, name: string}} item - the class.
   * @returns {Promise<void>} resolves when it is done and the list was read again.
   */
  async function label(ids, item) {
    pushRecent(project.id, item.id);
    let written = 0;
    try {
      for (let at = 0; at < ids.length; at += CHUNK) {
        const answer = await api(`${base}/labels/bulk`, { method: "POST", body: { image_ids: ids.slice(at, at + CHUNK), class_id: item.id } });
        written += answer.updated.length;
      }
    } catch (error) {
      if (!(error instanceof ApiError)) {
        throw error;
      }
    }
    if (written > 0) {
      showToast(t("ui.batch.done", { count: written, name: item.name }), { kind: "ok" });
      onLabeled();
    }
    await refresh();
  }

  /**
   * Ask a name, make the class and label the group with it.
   * @param {Array<string>} ids - the images of the group.
   */
  function create(ids) {
    const input = el("input", { class: "input", id: "unknown-class-name", type: "text", maxlength: "80", autocomplete: "off" });
    const problem = el("p", { class: "field-error", role: "alert", hidden: true });
    const body = el("div", { class: "form" }, el("label", { for: "unknown-class-name", text: t("ui.unknown.create.name") }), input, problem, el("p", { class: "muted", text: t("ui.unknown.create.note", { count: ids.length }) }));
    openDialog({
      title: t("ui.unknown.create.title"),
      body,
      initialFocus: "#unknown-class-name",
      actions: [{ label: t("ui.unknown.create.confirm"), kind: "primary", onClick: async () => {
        const name = input.value.trim();
        if (name === "") {
          problem.textContent = t("ui.unknown.create.empty");
          problem.hidden = false;
          return false;
        }
        try {
          const made = await api(`${base}/classes`, { method: "POST", body: { name }, quiet: true });
          project.classes.push(made);
          await label(ids, made);
        } catch (error) {
          if (!(error instanceof ApiError)) {
            throw error;
          }
          problem.textContent = codeText(error.code, error.params);
          problem.hidden = false;
          return false;
        }
        return true;
      } }],
    });
  }

  /**
   * Ask a class and label the group with it.
   * @param {Array<string>} ids - the images of the group.
   */
  function merge(ids) {
    openClassDialog({
      projectId: project.id,
      title: t("ui.unknown.merge.title", { count: ids.length }),
      notes: [t("ui.unknown.merge.note")],
      classes: project.classes,
      describe: (item) => t("ui.batch.label_as", { name: item.name }),
      onPick: (item) => label(ids, item),
    });
  }

  /**
   * Leave images out of the list, or take them back.
   * @param {Array<string>} ids - the images.
   * @param {boolean} undo - take them back.
   * @returns {Promise<void>} resolves when the list was read again.
   */
  async function ignore(ids, undo) {
    for (let at = 0; at < ids.length; at += CHUNK) {
      await api(`${base}/unknown/ignore`, { method: "POST", body: { image_ids: ids.slice(at, at + CHUNK), undo } });
    }
    showToast(t(undo ? "ui.unknown.shown_again" : "ui.unknown.ignored", { count: ids.length }), { kind: "ok" });
    await refresh();
  }

  /**
   * Draw one group.
   * @param {{id: string, size: number, images: Array<string>, sample: Array<string>}} cluster - the group.
   * @returns {HTMLElement} its card.
   */
  function card(cluster) {
    const thumbs = cluster.sample.map((id) => el("img", { src: `/api/images/${id}/thumb`, alt: "", loading: "lazy", decoding: "async" }));
    const buttons = [
      el("button", { type: "button", class: "btn btn-primary", onclick: () => create(cluster.images) }, icon("plus"), el("span", { text: t("ui.unknown.create") })),
      el("button", { type: "button", class: "btn btn-secondary", onclick: () => merge(cluster.images) }, icon("layers"), el("span", { text: t("ui.unknown.merge") })),
      el("button", { type: "button", class: "btn btn-secondary", onclick: () => ignore(cluster.images, false) }, icon("eye_off"), el("span", { text: t("ui.unknown.ignore") })),
    ];
    return el("li", { class: "unknown-card", "data-cluster": cluster.id }, el("p", { class: "unknown-count", text: t("ui.unknown.cluster", { count: cluster.size }) }), el("div", { class: "unknown-thumbs" }, ...thumbs), el("div", { class: "card-actions" }, ...buttons));
  }

  /**
   * Draw the report.
   */
  function paint() {
    const odd = report?.batches.some((item) => item.different) ?? false;
    if (report === null || report.model === null || (report.unknown === 0 && report.ignored === 0 && !odd)) {
      element.hidden = true;
      return;
    }
    element.hidden = false;
    const parts = [el("h3", { id: "unknown-title", text: t("ui.unknown.title") }), el("p", { class: "muted", text: t("ui.unknown.intro", { model: report.model }) })];
    const alert = batchAlert(report.batches);
    if (alert) {
      parts.push(alert);
    }
    if (report.clusters.length > 0) {
      parts.push(el("ul", { class: "unknown-list" }, ...report.clusters.map(card)));
    } else {
      parts.push(el("p", { class: "muted", text: t("ui.unknown.none", { count: report.unknown }) }));
    }
    if (report.ignored > 0) {
      parts.push(el("p", { class: "muted" }, el("span", { text: t("ui.unknown.ignored_line", { count: report.ignored }) }), " ", el("button", { type: "button", class: "btn btn-link", text: t("ui.unknown.show_again"), onclick: () => ignore(report.ignored_ids, true) })));
    }
    element.replaceChildren(...parts);
  }

  refresh();
  return { element, refresh };
}
