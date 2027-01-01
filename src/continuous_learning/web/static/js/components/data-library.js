/**
 * The Data page of one project: the Import and Export menus, the drop zone, the banners (progress, report, export),
 * the two tabs (Tasks and Images) and, in Images, the toolbar with the filters, the selection bar and the grid, tied
 * together. The filters start with the review filter of Label (To label | Suggestions to review | Labeled, with
 * counts, level chips and the held-back toggle), then "By class", "Reference" and the legend of the chips; "Review
 * these in Label" opens the same view in Label.
 *
 * The markup comes from `<template id="view-data">`; this module fills and drives it. Only one import runs at
 * a time per project, so the import buttons are disabled with a visible reason while one runs. Everything
 * listens with the `signal`, so leaving the page stops the polling, the drop zone and the observers.
 *
 * The page is one state object (`data/data-state.js`) that module-level functions read and write: `data/data-build.js`
 * builds the widgets, and `data-paint.js`, `data-scope.js`, `data-review.js`, `data-import.js`, `data-menus.js`,
 * `data-selection.js`, `data-tags.js`, `data-task-move.js`, `data-flags.js`, `data-views.js`, `data-controls.js`,
 * `data-drop.js`, `data-open.js` and `data-return.js` (all in `data/`) hold what the page does.
 * @module components/data-library
 */

import { buildFilters, buildLearn, buildTop } from "./data/data-build.js";
import { paintLanguage, wireControls } from "./data/data-controls.js";
import { wireDrop } from "./data/data-drop.js";
import { rememberReport } from "./data/data-import.js";
import { registerDataActions, wireImportButtons } from "./data/data-menus.js";
import { openPage } from "./data/data-open.js";
import { wireSelection } from "./data/data-selection.js";
import { wireSort } from "./data/data-sort.js";
import { putPlace, revealPlace, takePlace } from "./data/data-return.js";
import { createState } from "./data/data-state.js";
import { buildFlags } from "./data/data-flags.js";
import { buildTags } from "./data/data-tags.js";
import { buildSuggestionAnswers } from "./data/data-suggestions.js";
import { buildTaskMove } from "./data/data-task-move.js";
import { buildTextPrompt } from "./data/data-text-prompt.js";
import { buildKeepOneIn } from "./data/data-video-thin.js";
import { buildViews, restoreView } from "./data/data-views.js";

/**
 * Mount the Data page of a project.
 * @param {HTMLElement} root - the page (the cloned `view-data` template).
 * @param {{id: string, name: string, type: string, typeList: Object[], classes: Object[]}} project - the project, with the
 *   annotation type worked on and its classes (see `withTypes`).
 * @param {AbortSignal} signal - aborted when the person leaves the page.
 * @param {Object|null} [tasks] - the answer of `GET .../tasks` the page read just before (the Tasks panel opens with
 *   it), or null to read it.
 * @returns {Promise<void>} resolves when the first page of images (or the running import) is shown.
 */
export async function mountLibrary(root, project, signal, tasks = null) {
  const s = Object.assign(createState({ root, project, signal }), { openingTasks: tasks });
  rememberReport(s);
  buildTop(s);
  wireImportButtons(s);
  registerDataActions(s);
  buildFilters(s);
  buildTags(s);
  buildTaskMove(s);
  buildTextPrompt(s);
  buildKeepOneIn(s);
  buildSuggestionAnswers(s);
  buildViews(s);
  buildFlags(s);
  buildLearn(s);
  wireSelection(s);
  wireControls(s);
  wireSort(s);
  wireDrop(s);
  document.addEventListener("cl:language", () => paintLanguage(s), { signal });
  await restoreView(s);  // `?view=`: the filters of a saved view, before the first list is read
  const place = takePlace(project.id);  // back from an image opened in Label: the same filters, that image in view
  if (place !== null) {
    putPlace(s, place);
  }
  await openPage(s);
  if (place !== null) {
    await revealPlace(s, place);
  }
}
