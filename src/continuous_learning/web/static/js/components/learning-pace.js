/**
 * App settings: the learning pace and the time limit of a job. "Balanced" keeps the app responsive while a version
 * learns, "Fastest" gives the learning everything; a job of a model that runs longer than the limit (in minutes, 0 for
 * none) is stopped. It reads and saves `learning_pace` and `job_max_minutes` of `GET/PUT /api/storage/settings`.
 * @module components/learning-pace
 */

import { ApiError, api, errorText } from "../shell/api.js";
import { showToast } from "../shell/toast.js";

/**
 * Mark the chip of the pace in use.
 * @param {HTMLElement} card - the card.
 * @param {string} pace - `balanced` or `fastest`.
 */
function mark(card, pace) {
  for (const chip of card.querySelectorAll("[data-pace-choice]")) {
    chip.setAttribute("aria-pressed", String(chip.dataset.paceChoice === pace));
  }
}

/**
 * Save a pace and mark it.
 * @param {HTMLElement} card - the card.
 * @param {string} pace - the pace chosen.
 * @returns {Promise<void>} resolves when saved (or refused, with a message).
 */
async function choose(card, pace) {
  const saved = await save({ learning_pace: pace });
  if (saved) {
    mark(card, saved.learning_pace);
  }
}

/**
 * Save settings, telling the person when they are refused.
 * @param {object} body - the settings to change.
 * @returns {Promise<object|null>} the settings after the change, or null when refused.
 */
async function save(body) {
  try {
    return await api("/api/storage/settings", { method: "PUT", body, quiet: true });
  } catch (failure) {
    if (!(failure instanceof ApiError)) {
      throw failure;
    }
    showToast(errorText(failure), { kind: "error" });
    return null;
  }
}

/**
 * Save the time limit typed in the field and show the one kept.
 * @param {HTMLInputElement} input - the field of the limit, in minutes.
 * @returns {Promise<void>} resolves when saved (or refused, with a message).
 */
async function saveLimit(input) {
  const minutes = Number(input.value || "0");
  if (!Number.isInteger(minutes) || minutes < Number(input.min) || minutes > Number(input.max)) {
    input.reportValidity();
    return;
  }
  const saved = await save({ job_max_minutes: minutes });
  if (saved) {
    input.value = String(saved.job_max_minutes);
  }
}

/**
 * Connect the chips of the card and show the pace in use.
 * @param {HTMLElement|null} card - the card (`#pace-card`).
 * @returns {Promise<void>} resolves when the pace is shown.
 */
export async function showLearningPace(card) {
  if (!card) {
    return;
  }
  for (const chip of card.querySelectorAll("[data-pace-choice]")) {
    chip.addEventListener("click", () => choose(card, chip.dataset.paceChoice));
  }
  const limit = card.querySelector("#job-limit");
  limit?.addEventListener("change", () => saveLimit(limit));
  try {
    const settings = await api("/api/storage/settings", { quiet: true });
    mark(card, settings.learning_pace);
    if (limit) {
      limit.value = String(settings.job_max_minutes ?? 0);
    }
  } catch (failure) {
    if (!(failure instanceof ApiError)) {
      throw failure;
    }
  }
}
