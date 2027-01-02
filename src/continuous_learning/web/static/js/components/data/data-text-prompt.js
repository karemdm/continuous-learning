/**
 * Suggest by text: a button of the selection bar of a project of boxes that asks OWLv2 for the boxes of each class
 * from a text, on the selected images nobody labeled. Each class has its own text, its name at first, which the
 * person may change or empty (an empty text is not looked for); the texts are remembered per project. The boxes come
 * back as Uncertain suggestions with their score, reviewed like the suggestions of a version.
 * @module components/data/data-text-prompt
 */

import { ApiError, api, errorText } from "../../shell/api.js";
import { openDialog } from "../../shell/dialog.js";
import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";
import { icon } from "../../shell/icons.js";
import { pollJob } from "../../shell/poll.js";
import { readSetting, writeSetting } from "../../shell/store.js";
import { showToast } from "../../shell/toast.js";
import { BOX_TYPES } from "../../shell/types.js";
import { askConsent } from "../learn-consent.js";
import { readSelectedImages } from "../selected-images.js";
import { refreshData } from "./data-review.js";

/** The longest text of a class, as the server takes it. */
export const TEXT_MAX = 200;
/** The states of an image that a person has started (the server leaves such an image as it is). */
const STARTED = new Set(["in_progress", "complete", "no_object"]);

/**
 * The key under which the texts of a project and type are remembered.
 * @param {{id: string, type: string}} project - the project.
 * @returns {string} the key.
 */
function textsKey(project) {
  return `text_prompt_${project.id}_${project.type}`;
}

/**
 * Read the texts used last time for a project and type.
 * @param {{id: string, type: string}} project - the project.
 * @returns {Object} class id to its text (empty when none was kept or it cannot be read).
 */
function rememberedTexts(project) {
  try {
    const kept = JSON.parse(readSetting(textsKey(project), "{}"));
    return kept && typeof kept === "object" ? kept : {};
  } catch (error) {
    return {};
  }
}

/**
 * Tell whether nobody labeled an image, so that it receives suggestions.
 * @param {Object} image - the image as the grid holds it.
 * @returns {boolean} true when no person started its boxes.
 */
export function isUnlabeled(image) {
  return !STARTED.has(image.status);
}

/**
 * Give the text each class starts with: the one remembered, else its name.
 * @param {Object[]} classes - the classes of the type (`{id, name}`).
 * @param {Object} remembered - class id to the text used last time.
 * @returns {Object} class id to its text.
 */
export function startingTexts(classes, remembered) {
  return Object.fromEntries(classes.map((item) => [item.id, typeof remembered?.[item.id] === "string" ? remembered[item.id] : item.name]));
}

/**
 * Add the button to the selection bar of a project of boxes.
 * @param {Object} s - the state of the page.
 */
export function buildTextPrompt(s) {
  if (!BOX_TYPES.has(s.project.type)) {
    return;
  }
  const button = el("button", { type: "button", class: "btn btn-secondary btn-sm", id: "selection-text-prompt" }, icon("box"), el("span", { "data-i18n": "ui.data.text_prompt.button", text: t("ui.data.text_prompt.button") }));
  button.addEventListener("click", () => openTextPrompt(s));
  s.q("#selection-bar").insertBefore(button, s.q("#selection-remove"));
}

/**
 * Build the field of the text of one class.
 * @param {{id: string, name: string}} item - the class.
 * @param {string} text - the text it starts with.
 * @returns {{row: HTMLElement, input: HTMLInputElement}} the row and its input.
 */
function textField(item, text) {
  const input = el("input", { class: "input", id: `text-prompt-${item.id}`, value: text, maxlength: String(TEXT_MAX), "data-class": item.id });
  return { row: el("div", { class: "field" }, el("label", { class: "field-label", for: input.id, text: item.name }), input), input };
}

/**
 * Follow the job until it ends, then say what it did and read the page again.
 * @param {Object} s - the state of the page.
 * @param {Object} job - the queued job.
 * @returns {Promise<void>} resolves when the job ended (or the page was left).
 */
async function followPrompt(s, job) {
  showToast(t("ui.data.text_prompt.queued"), { kind: "ok" });
  const ended = await pollJob(job.id, () => undefined, s.signal);
  if (ended === null) {
    return;
  }
  if (ended.state === "done") {
    const { suggested = 0, empty = 0, labeled = 0 } = ended.result ?? {};
    showToast(t("ui.data.text_prompt.done", { count: suggested, empty, labeled }), { kind: "ok" });
    refreshData(s);
  } else if (ended.state === "failed") {
    showToast(t("ui.data.text_prompt.failed"), { kind: "error" });
  }
}

/**
 * Send the request, asking first when files must be downloaded.
 * @param {Object} s - the state of the page.
 * @param {Object} body - `{image_ids, texts}`.
 * @param {HTMLElement} failure - where a refusal goes.
 * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when it was refused.
 */
async function sendPrompt(s, body, failure) {
  failure.textContent = "";
  const url = `/api/projects/${s.project.id}/types/${encodeURIComponent(s.project.type)}/suggestions/text`;
  try {
    const job = await api(url, { method: "POST", body, quiet: true });
    followPrompt(s, job);
    return undefined;
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    if (error.code === "weights_consent_required" && !body.consent) {
      const agreed = await askConsent(error.params, "ui.data.text_prompt.consent_accept", "OWLv2");
      return agreed ? sendPrompt(s, { ...body, consent: true }, failure) : false;
    }
    failure.textContent = errorText(error);
    return false;
  }
}

/**
 * Read the texts of the fields, remember them, and send the request.
 * @param {Object} s - the state of the page.
 * @param {string[]} ids - the selected images.
 * @param {HTMLInputElement[]} inputs - the text fields.
 * @param {HTMLElement} failure - where a refusal goes.
 * @returns {Promise<boolean|undefined>} false (keeps the dialog open) when no class has a text or it was refused.
 */
function submitPrompt(s, ids, inputs, failure) {
  const texts = Object.fromEntries(inputs.map((input) => [input.dataset.class, input.value.trim()]));
  if (Object.values(texts).every((text) => text === "")) {
    failure.textContent = t("ui.data.text_prompt.empty");
    return Promise.resolve(false);
  }
  writeSetting(textsKey(s.project), JSON.stringify(texts));
  return sendPrompt(s, { image_ids: ids, texts }, failure);
}

/**
 * Open the dialog of the texts for the selected images nobody labeled, and say how many are left out.
 * @param {Object} s - the state of the page.
 * @returns {Promise<void>} resolves when the dialog is open.
 */
async function openTextPrompt(s) {
  if (s.classes.length === 0) {
    showToast(t("ui.data.selection.no_classes"), { kind: "error" });
    return;
  }
  const images = await readSelectedImages(s.grid);
  if (!images) {
    return;
  }
  const ids = images.filter(isUnlabeled).map((image) => image.id);
  if (ids.length === 0) {
    openDialog({ title: t("ui.data.text_prompt.button"), body: el("p", { text: t("ui.data.text_prompt.none") }) });
    return;
  }
  const skipped = images.length - ids.length;
  const texts = startingTexts(s.classes, rememberedTexts(s.project));
  const fields = s.classes.map((item) => textField(item, texts[item.id]));
  const inputs = fields.map((field) => field.input);
  const notice = el("p", { class: "field-error", role: "alert" });
  const body = el(
    "div",
    { class: "form" },
    el("p", { text: t("ui.data.text_prompt.body", { count: ids.length }) }),
    skipped > 0 ? el("p", { class: "muted", text: t("ui.data.text_prompt.skipped", { count: skipped }) }) : null,
    el("p", { class: "muted", text: t("ui.data.text_prompt.hint") }),
    ...fields.map((field) => field.row),
    notice,
  );
  openDialog({
    title: t("ui.data.text_prompt.title", { count: ids.length }),
    body,
    actions: [{ label: t("ui.data.text_prompt.confirm"), kind: "primary", onClick: () => submitPrompt(s, ids, inputs, notice) }],
  });
}
