/**
 * The model score in the tooltips of the grid: the suggestion chip of a tile of a class of the whole image, and the
 * marks chip of a tile of boxes, polygons and masks (the scores of its suggestions, best first). The list of images
 * does not carry the score, so a chip of a class reads the suggestion of its image the first time the pointer rests
 * on it; the outlines carry the scores of the objects. An image kept to measure never shows a score.
 * @module components/grid/grid-score
 */

import { api } from "../../shell/api.js";
import { formatDecimal } from "../../shell/format.js";
import { t } from "../../shell/i18n.js";
import { ANOMALY, typePath } from "../../shell/types.js";
import { scoreWords } from "../provenance-chip.js";

/** The most scores the tooltip of a tile lists. */
const LISTED_MAX = 8;

/**
 * Add the model score to the tooltip of the suggestion chip under the pointer, the first time it rests there.
 * @param {Object} s - the state of the grid (`projectId` and the `type` of its `scope`).
 * @param {PointerEvent} event - the pointer event.
 * @returns {Promise<void>} resolves when the tooltip says the score (or nothing could be read).
 */
export async function readTileScore(s, event) {
  const chip = event.target instanceof Element ? event.target.closest(".thumb-suggest .suggest-chip") : null;
  const id = chip?.closest(".thumb")?.dataset.id;
  if (!chip || !id || chip.dataset.scored) {
    return;
  }
  chip.dataset.scored = "reading";
  const type = s.scope.type;
  let found = null;
  try {
    found = await api(`${typePath(s.projectId, type)}/suggestions/${encodeURIComponent(id)}`, { quiet: true });
  } catch {
    delete chip.dataset.scored;  // the next rest reads it again
    return;
  }
  chip.dataset.scored = "yes";
  if (!found?.has_suggestion || !chip.isConnected) {
    return;
  }
  const words = scoreWords({ value: found.score ?? null, threshold: found.threshold ?? null, anomaly: type === ANOMALY });
  const said = `${chip.title}. ${words.said}`;
  chip.title = said;
  chip.setAttribute("aria-label", said);
}

/**
 * Say the model scores of the suggestions of a tile of objects, best first.
 * @param {Array<{suggested?: boolean, score?: ?number}>} items - the outlines of the image.
 * @param {{reference?: {seen?: boolean}}} image - the image (kept to measure: no score is said).
 * @returns {string} for example "Model scores: 0.82 · 0.55. ...", the words of "no score" for hard masks, or "".
 */
export function outlineScores(items, image) {
  const guesses = items.filter((item) => item.suggested);
  if (guesses.length === 0 || (image.reference && !image.reference.seen)) {
    return "";
  }
  const scores = guesses.map((item) => item.score).filter((score) => score != null).sort((first, second) => second - first);
  if (scores.length === 0) {
    return scoreWords({ value: null }).said;
  }
  const listed = scores.slice(0, LISTED_MAX).map((score) => formatDecimal(score)).join(" · ");
  return t("ui.learn.score.list", { scores: scores.length > LISTED_MAX ? `${listed} …` : listed });
}

/**
 * Put the scores the outlines gave (`data-scores` of the tile) in the tooltip of its marks chip.
 * @param {HTMLElement} cell - the tile.
 */
export function showOutlineScores(cell) {
  const chip = cell.querySelector(".thumb-marks.is-suggested");
  if (!chip) {
    return;
  }
  const said = [chip.dataset.said ?? "", cell.dataset.scores ?? ""].filter(Boolean).join(" · ");
  chip.title = said;
  const reader = chip.querySelector(".sr-only");
  if (reader) {
    reader.textContent = said;
  }
}
