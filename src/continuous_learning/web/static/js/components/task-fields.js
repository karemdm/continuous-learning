/**
 * The two fields every import asks for: the name of the new task (the suggestion is `Task <n>`) and the images
 * per job (empty is one job with every image). Folder, files, drop and labeled import all use it, so the choice
 * is the same everywhere; the images per job is remembered for the project in this browser. One line above them says
 * what a task and a job are.
 *
 * The checks here only save a round trip (a name already in use, a size that is not a whole number from 1 to
 * 100000); the server decides and its refusal is written under the field too.
 * @module components/task-fields
 */

import { codeText } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { readSetting, writeSetting } from "../shell/store.js";

/** The most images per job the server accepts. */
export const JOB_SIZE_MAX = 100000;

const KEY_PREFIX = "job_size_";
const DEFAULT_NAME = /^Task (\d+)$/i;

/**
 * Suggest the name of the next task: `Task <n>` with n one more than the highest number in use.
 * @param {Array<{name: string}>} tasks - the tasks of the project.
 * @returns {string} for example "Task 3".
 */
export function suggestTaskName(tasks) {
  let highest = 0;
  for (const task of tasks) {
    const found = DEFAULT_NAME.exec(task.name.trim());
    if (found) {
      highest = Math.max(highest, Number(found[1]));
    }
  }
  return `Task ${highest + 1}`;
}

/**
 * Read the images per job typed by the person.
 * @param {string} text - the field text.
 * @returns {{size: number|null, valid: boolean}} `size` null for an empty field (one job); `valid` false when the
 *   text is not a whole number from 1 to 100000.
 */
export function parseJobSize(text) {
  const trimmed = text.trim();
  if (trimmed === "") {
    return { size: null, valid: true };
  }
  const size = /^\d+$/.test(trimmed) ? Number(trimmed) : NaN;
  return Number.isInteger(size) && size >= 1 && size <= JOB_SIZE_MAX ? { size, valid: true } : { size: null, valid: false };
}

/**
 * Tell how many jobs a number of images makes.
 * @param {number} images - the images of the task.
 * @param {number|null} size - images per job (null for one job).
 * @returns {number} the jobs (at least 1 when there are images, 0 for none).
 */
export function jobCount(images, size) {
  if (images <= 0) {
    return 0;
  }
  return size === null ? 1 : Math.ceil(images / size);
}

/**
 * Build the fields.
 * @param {Object} options - what they start with.
 * @param {string} options.projectId - the project (the images per job is remembered for it).
 * @param {Array<{name: string}>} options.tasks - its tasks (for the suggestion and the "name in use" check).
 * @param {number|null} [options.images] - how many images will be added when known (files), to say how many jobs
 *   that makes.
 * @param {string} [options.idPrefix] - a prefix for the ids of the controls (unique in the dialog).
 * @returns {{element: HTMLElement, values: Function, validate: Function, remember: Function, showError: Function,
 *   input: HTMLElement}} the block to place; `values()` gives `{task_name, job_size}` for the request;
 *   `validate()` writes the error of a wrong field and returns false; `remember()` keeps the images per job;
 *   `showError(error, text)` writes a refusal of the server where it belongs; `input` is the name field.
 */
export function createTaskFields({ projectId, tasks, images = null, idPrefix = "task" }) {
  const s = buildFields(projectId, tasks, images, idPrefix);
  s.size.addEventListener("input", () => paintPlan(s));
  paintPlan(s);
  return {
    element: s.element,
    input: s.name,
    values: () => values(s),
    validate: () => validate(s),
    remember: () => writeSetting(KEY_PREFIX + projectId, s.size.value.trim()),
    showError: (error, text) => showError(s, error, text),
  };
}

/**
 * Build the controls of the two fields and the state that holds them.
 * @param {string} projectId - the project.
 * @param {Array<{name: string}>} tasks - its tasks.
 * @param {number|null} images - how many images will be added, when known.
 * @param {string} idPrefix - the prefix of the ids.
 * @returns {Object} the state of the fields.
 */
function buildFields(projectId, tasks, images, idPrefix) {
  const nameId = `${idPrefix}-name`;
  const sizeId = `${idPrefix}-job-size`;
  const nameError = el("p", { class: "field-error", id: `${nameId}-error`, role: "alert" });
  const sizeError = el("p", { class: "field-error", id: `${sizeId}-error`, role: "alert" });
  const plan = el("p", { class: "muted task-plan", id: `${sizeId}-plan`, "aria-live": "polite" });
  const name = el("input", {
    class: "input",
    id: nameId,
    type: "text",
    autocomplete: "off",
    maxlength: "100",
    "aria-describedby": nameError.id,
    value: suggestTaskName(tasks),
  });
  const size = el("input", {
    class: "input task-job-size",
    id: sizeId,
    type: "text",
    inputmode: "numeric",
    autocomplete: "off",
    placeholder: t("ui.tasks.field.job_size_placeholder"),
    "aria-describedby": `${sizeId}-hint ${plan.id} ${sizeError.id}`,
    value: readSetting(KEY_PREFIX + projectId, "") ?? "",
  });
  const element = el(
    "div",
    { class: "form task-fields" },
    el("p", { class: "muted task-what", text: t("ui.tasks.what") }),  // a newcomer meets the words task and job here first
    el("div", { class: "field" }, el("label", { class: "field-label", for: nameId, text: t("ui.tasks.field.name") }), name, nameError),
    el(
      "div",
      { class: "field" },
      el("label", { class: "field-label", for: sizeId, text: t("ui.tasks.field.job_size") }),
      size,
      el("p", { class: "muted", id: `${sizeId}-hint`, text: t("ui.tasks.field.job_size_hint") }),
      plan,
      sizeError,
    ),
  );
  return { tasks, images, name, size, nameError, sizeError, plan, element };
}

/**
 * Say how many jobs the images make with the images per job typed now.
 * @param {Object} s - the state of the fields.
 */
function paintPlan(s) {
  const { size: typed, valid } = parseJobSize(s.size.value);
  if (s.images === null || s.images <= 0 || !valid) {
    s.plan.textContent = "";
    return;
  }
  s.plan.textContent =
    typed === null || typed >= s.images
      ? t("ui.tasks.plan.single", { count: s.images })
      : t("ui.tasks.plan.jobs", { count: jobCount(s.images, typed), size: typed });
}

/**
 * Clear both errors.
 * @param {Object} s - the state of the fields.
 */
function clearErrors(s) {
  s.nameError.textContent = "";
  s.sizeError.textContent = "";
  s.name.removeAttribute("aria-invalid");
  s.size.removeAttribute("aria-invalid");
}

/**
 * Write an error under a field and mark it.
 * @param {HTMLElement} input - the control.
 * @param {HTMLElement} holder - the element that receives the text.
 * @param {string} text - the translated text.
 */
function fail(input, holder, text) {
  holder.textContent = text;
  input.setAttribute("aria-invalid", "true");
  input.focus();
}

/**
 * Give the fields as the request needs them.
 * @param {Object} s - the state of the fields.
 * @returns {{task_name: string|undefined, job_size: number|null}} an empty name is left out (the server suggests one)
 *   and an empty size is null (one job).
 */
function values(s) {
  const name = s.name.value.trim();
  return { task_name: name === "" ? undefined : name, job_size: parseJobSize(s.size.value).size };
}

/**
 * Check the fields and write the error of the first wrong one.
 * @param {Object} s - the state of the fields.
 * @returns {boolean} true when both are fine.
 */
function validate(s) {
  clearErrors(s);
  const typed = s.name.value.trim().toLowerCase();
  if (typed !== "" && s.tasks.some((task) => task.name.trim().toLowerCase() === typed)) {
    fail(s.name, s.nameError, codeText("task_name_taken", { name: s.name.value.trim() }));
    return false;
  }
  if (!parseJobSize(s.size.value).valid) {
    fail(s.size, s.sizeError, codeText("job_size_invalid", { max: JOB_SIZE_MAX }));
    return false;
  }
  return true;
}

/**
 * Write a refusal of the server under the field it is about.
 * @param {Object} s - the state of the fields.
 * @param {{code: string, message: string}} error - the error of the API.
 * @param {string} text - its translated text.
 * @returns {boolean} true when it belonged to one of the fields (false: show it elsewhere).
 */
function showError(s, error, text) {
  clearErrors(s);
  if (["task_name_taken", "task_name_empty", "task_name_too_long", "name_invalid"].includes(error.code)) {
    fail(s.name, s.nameError, text);
    return true;
  }
  if (error.code === "job_size_invalid") {
    fail(s.size, s.sizeError, text);
    return true;
  }
  return false;
}
