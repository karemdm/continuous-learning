/**
 * The "Templates" card of the application Settings: the saved project templates, each with its annotation types and
 * the number of classes, and a button to delete it (after a confirmation that says projects made from it stay as
 * they are). Templates are saved from the actions menu of a project and used in the New project dialog.
 * @module components/template-list
 */

import { ApiError, api, errorText, quietly } from "../shell/api.js";
import { openDialog } from "../shell/dialog.js";
import { clear, el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { showToast } from "../shell/toast.js";
import { classSwatch } from "./class-chip.js";

const MAX_SWATCHES = 6;

/**
 * Delete a template and say so; a refusal stays in the dialog.
 * @param {{id: string, name: string}} template - the template.
 * @param {HTMLElement} error - where a refusal is written.
 * @param {Function} done - called after the template is gone.
 * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when the server refused.
 */
async function deleteTemplate(template, error, done) {
  try {
    await api(`/api/templates/${template.id}`, { method: "DELETE", quiet: true });
  } catch (failure) {
    if (!(failure instanceof ApiError)) {
      throw failure;
    }
    error.textContent = errorText(failure);
    return false;
  }
  showToast(t("ui.settings.template.deleted", { name: template.name }), { kind: "ok" });
  done();
  return undefined;
}

/**
 * Ask before deleting a template.
 * @param {{id: string, name: string}} template - the template.
 * @param {Function} done - called after the template is gone.
 */
function confirmDelete(template, done) {
  const error = el("p", { class: "field-error", role: "alert" });
  openDialog({
    title: t("ui.settings.template.delete_title", { name: template.name }),
    body: el("div", {}, el("p", { text: t("ui.settings.template.delete_body") }), error),
    actions: [{ label: t("ui.settings.template.delete_confirm"), kind: "danger", onClick: () => deleteTemplate(template, error, done) }],
  });
}

/**
 * Build the line of a template.
 * @param {Object} template - the template, as `GET /api/templates` gives it.
 * @param {Function} reload - read the list again.
 * @returns {HTMLElement} the `<li>`.
 */
function templateRow(template, reload) {
  const swatches = el("span", { class: "class-swatches", "aria-hidden": "true" });
  for (const item of template.classes.slice(0, MAX_SWATCHES)) {
    swatches.append(classSwatch(item));
  }
  const types = template.types.map((type) => t(`ui.type.${type}.chip`)).join(", ");
  return el(
    "li",
    { class: "storage-row", "data-template": template.id },
    el("span", { class: "storage-name" }, el("span", { text: template.name })),
    el("span", { class: "storage-detail" }, swatches, ` ${types} · ${t("ui.settings.template.classes", { count: template.classes.length })}`),
    el("button", {
      type: "button",
      class: "btn btn-secondary",
      "data-template-delete": template.id,
      "aria-label": t("ui.settings.template.delete", { name: template.name }),
      text: t("ui.settings.template.delete_short"),
      onclick: () => confirmDelete(template, reload),
    }),
  );
}

/**
 * Draw the card again when the language changes, and stop listening once the card left the page.
 * @param {HTMLElement} card - the card.
 */
function followLanguage(card) {
  const stop = new AbortController();
  document.addEventListener(
    "cl:language",
    () => {
      if (card.isConnected) {
        draw(card);
      } else {
        stop.abort();
      }
    },
    { signal: stop.signal },
  );
}

/**
 * Fill the Templates card of Settings (and keep it in the language in use).
 * @param {HTMLElement} card - the card, with its `[data-templates-body]`.
 * @returns {Promise<void>} resolves when the list is shown.
 */
export async function showTemplates(card) {
  followLanguage(card);
  await draw(card);
}

/**
 * Read the templates and draw the list.
 * @param {HTMLElement} card - the card.
 * @returns {Promise<void>} resolves when the list is shown.
 */
async function draw(card) {
  const body = card.querySelector("[data-templates-body]");
  const answer = await quietly(api("/api/templates", { quiet: true }));
  clear(body);
  const templates = answer?.templates ?? [];
  if (templates.length === 0) {
    body.append(el("p", { class: "muted", text: t("ui.settings.templates_empty") }));
    return;
  }
  const list = el("ul", { class: "storage-list" });
  for (const item of templates) {
    list.append(templateRow(item, () => draw(card)));
  }
  body.append(list);
}
