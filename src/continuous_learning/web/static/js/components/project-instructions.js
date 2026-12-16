/**
 * The section "Labeling instructions" of the project Settings: an optional text that tells every person how to
 * label this project (what each class covers, the hard cases, what to skip). Label shows it from its help button and
 * opens it on the first visit. An empty text removes the instructions.
 * @module components/project-instructions
 */

import { ApiError, api, errorText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";

/** The longest text the API keeps. */
export const INSTRUCTIONS_MAX = 5000;

/**
 * Draw the section in its host.
 * @param {HTMLElement} host - the `<section>` of the Settings page.
 * @param {{id: string, instructions?: string}} project - the project; its `instructions` follow what was saved.
 */
export function mountProjectInstructions(host, project) {
  const input = el("textarea", { id: "project-instructions-text", class: "input instructions-input", rows: "6", maxlength: String(INSTRUCTIONS_MAX), "aria-describedby": "project-instructions-left" });
  input.value = project.instructions ?? "";
  const left = el("p", { class: "muted field-hint", id: "project-instructions-left" });
  const status = el("p", { class: "muted check-status", role: "status" });
  const save = el("button", { type: "button", class: "btn btn-primary", text: t("ui.project.instructions.save") });
  input.addEventListener("input", () => {
    showLeft(left, input);
    status.textContent = "";
  });
  save.addEventListener("click", () => send({ project, input, status, save }));
  showLeft(left, input);
  host.replaceChildren(
    el("div", { class: "section-head" }, el("h2", { class: "section-title", id: "project-instructions-title", text: t("ui.project.instructions.title") })),
    el("p", { class: "muted prose", text: t("ui.project.instructions.intro") }),
    el("div", { class: "field" }, el("label", { class: "field-label", for: input.id, text: t("ui.project.instructions.label") }), input, left),
    el("div", { class: "check-actions" }, save, status),
  );
  host.setAttribute("aria-labelledby", "project-instructions-title");
  host.hidden = false;
}

/**
 * Say how many characters the instructions can still take.
 * @param {HTMLElement} left - the line under the field.
 * @param {HTMLTextAreaElement} input - the field.
 */
function showLeft(left, input) {
  left.textContent = t("ui.project.instructions.left", { count: INSTRUCTIONS_MAX - input.value.length });
}

/**
 * Save the text and say whether it was kept.
 * @param {{project: Object, input: HTMLTextAreaElement, status: HTMLElement, save: HTMLButtonElement}} s - the parts.
 * @returns {Promise<void>} resolves when the API has answered.
 */
async function send(s) {
  s.save.disabled = true;
  try {
    const saved = await api(`/api/projects/${s.project.id}`, { method: "PATCH", quiet: true, body: { instructions: s.input.value } });
    s.project.instructions = saved.instructions;
    s.input.removeAttribute("aria-invalid");
    s.status.textContent = t(saved.instructions ? "ui.project.instructions.saved" : "ui.project.instructions.cleared");
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    s.input.setAttribute("aria-invalid", "true");
    s.status.textContent = errorText(error);
  } finally {
    s.save.disabled = false;
  }
}
