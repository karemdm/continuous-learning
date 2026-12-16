/**
 * App settings: the learning pace. "Balanced" keeps the app responsive while a version learns, "Fastest" gives the
 * learning everything. It reads and saves `learning_pace` of `GET/PUT /api/storage/settings`.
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
  try {
    const saved = await api("/api/storage/settings", { method: "PUT", body: { learning_pace: pace }, quiet: true });
    mark(card, saved.learning_pace);
  } catch (failure) {
    if (!(failure instanceof ApiError)) {
      throw failure;
    }
    showToast(errorText(failure), { kind: "error" });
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
  try {
    const settings = await api("/api/storage/settings", { quiet: true });
    mark(card, settings.learning_pace);
  } catch (failure) {
    if (!(failure instanceof ApiError)) {
      throw failure;
    }
  }
}
