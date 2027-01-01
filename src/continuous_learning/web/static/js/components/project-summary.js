/**
 * What the project pages say about the work. Overview: the next step (one band with the buttons to open Data and
 * Label), three numbers, the card "Labels" (`labels-card.js`), the tasks with how much of each is labeled and the
 * classes with their images. Settings: the annotation types of the project with their counts (`project-types.js`).
 *
 * The next step is a fixed rule over a few numbers (classes, images, labeled images of the type worked on, the
 * reference labels kept hidden to measure, the suggestions waiting for review and the versions learned): no classes,
 * no images, nothing to label but references, only suggestions left to review, nothing labeled, some labeled (and,
 * before the first version, every class at its goal: ready to learn, labeling may go on), all labeled and ready to learn; once versions exist and nothing is left to label, make the only version current, choose
 * a current version among several or stay up to date. The reference images are not work to be done, so they leave the
 * count of what is left. It never needs the server to decide, so the page
 * answers at once. Only the types that exist can be added to a project; the ones that arrive later are not listed.
 * @module components/project-summary
 */

import { api, report } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { formatDecimal, formatNumber, formatPercent } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { jobName, jobProgress } from "../shell/job-names.js";
import { findPausedJob, projectJobs, resumeJob } from "../shell/poll.js";
import { requestTask } from "../shell/image-filter.js";
import { BOX_TYPES, LEARN_TYPES, SHAPE_TYPES, loadCatalogue, typePath } from "../shell/types.js";
import { classSwatch, shownClassName } from "./class-chip.js";
import { examplesLabel } from "./learn-texts.js";
import { readMarks } from "./image-flags.js";
import { drawGoalCard, goalReached, readGoal } from "./goal-card.js";
import { drawLabels, labelsRow } from "./labels-card.js";
import { markRows } from "./mark-links.js";
import { measureStatus } from "../shell/measure.js";
import { primaryOf } from "./run-cells.js";
import { answersImages } from "./version-card.js";
import { answeringVersion, suggestButton, suggestOnNew } from "./suggest-new.js";
import { imagesCell, progressBar, taskLabelButton } from "./task-list.js";
import { changeTypeDialog } from "./change-type-dialog.js";
import { damagedFile, drawDamagedProject } from "./damaged-project.js";
import { addType, drawTypes, saveMultiLabel, tableHead } from "./project-types.js";
import { sectionHref } from "../shell/current-project.js";
import { modelsHref } from "../shell/routes.js";
import { labelableImages, labeledSummary, progressFraction, progressSentence } from "../shell/progress.js";

/** The steps whose sentence has a version of its own for each kind of type (`ui.next.<step>.text_<kind>`). */
const KIND_STEP_TEXTS = {
  boxes: new Set(["classes", "label", "ready", "done"]),
  shapes: new Set(["classes", "label", "ready", "done"]),
  multi: new Set(["classes"]),
};

export { labelableImages };

/**
 * Choose the next step of a project.
 * @param {Object} counts - the numbers the rule needs.
 * @param {number} counts.classes - classes of the type worked on.
 * @param {number} counts.images - images of the project.
 * @param {number} counts.labeled - images with a label in that type.
 * @param {number} [counts.references] - images that keep a hidden reference label (they measure; they are not work).
 * @param {number} [counts.toReview] - images with a model suggestion waiting for review (0 for a type without them).
 * @param {number} [counts.toLabel] - images with no label and no suggestion (every image left when the type has no
 *   suggestions to count).
 * @param {number} [counts.versions] - versions learned for the type.
 * @param {boolean} [counts.goalReached] - whether every class reached the goal of the card "Progress".
 * @param {boolean} [counts.hasCurrent] - whether one of them is the current version.
 * @param {boolean} [counts.measured] - whether the current version has a measure (false when it ended without one).
 * @param {boolean} [counts.learning] - whether a learning of the type is queued or running (`learningJob`, its job,
 *   names it in the band).
 * @param {boolean} [counts.paused] - whether the last learning of the type was paused and can go on from where it
 *   stopped (`pausedJob`, its job, is what Resume puts back in the queue).
 * @returns {"classes"|"images"|"learning"|"paused"|"measure"|"label"|"review"|"keep"|"goal"|"ready"|"done"|"version"|"versions"|"current"|"unmeasured"} no classes yet,
 *   no images yet, a learning runs, a learning waits to be resumed, every image is a reference, suggestions wait for review and no image is left without one, nothing
 *   labeled yet, some labeled, some labeled with every class at its goal and no version yet, everything that can be labeled is (and references remain: ready to learn), or every
 *   image labeled; when versions exist and nothing is left to label, "version" (the only one is not current: there is
 *   nothing to choose among), "versions" (several, none current), "current" (up to date) or "unmeasured" (current, but with no measure).
 */
export function pickNextStep({ classes, images, labeled, references = 0, toReview = 0, toLabel = 0, versions = 0, goalReached = false, hasCurrent = false, measured = true, learning = false, paused = false }) {
  if (classes === 0) {
    return "classes";
  }
  if (images === 0) {
    return "images";
  }
  if (learning) {
    return "learning";  // the button to learn would invite a second click while one runs
  }
  if (paused) {
    return "paused";  // Learn would start a second learning beside the paused one
  }
  const work = labelableImages(images, references);
  if (toReview > 0 && toLabel === 0 && labeled < work) {
    return "review";  // the suggestions are what is left to do: keep labeling would send the person past them
  }
  if (labeled === 0) {
    return work === 0 ? "measure" : "label";
  }
  if (labeled < work) {
    return goalReached && versions === 0 ? "goal" : "keep";  // the goal says a first learning can start
  }
  if (versions > 0) {
    if (hasCurrent) {
      return measured ? "current" : "unmeasured";  // already learned and one is pinned: nothing is pending
    }
    return versions === 1 ? "version" : "versions";  // what is left is in Models: pin the only version, or choose one
  }
  return references > 0 ? "ready" : "done";
}

/**
 * Build one number tile.
 * @param {string} label - what it counts.
 * @param {string} value - the number, already formatted.
 * @param {HTMLElement|null} [bar] - a progress bar under the number.
 * @param {string|null} [note] - a small muted note after the number.
 * @returns {HTMLElement} the tile (a `<div>` with a `dt` and a `dd`, to sit in a `dl`).
 */
function metric(label, value, bar = null, note = null) {
  return el("div", { class: "metric" }, el("dt", { class: "metric-label", text: label }), el("dd", { class: "metric-value" }, value, bar, note === null ? null : el("span", { class: "metric-note muted", text: note })));
}

/** The one button of each step but "classes": the address it opens, its icon (null: none) and its words (`ui.next.<step>.action`). */
const STEP_LINKS = {
  images: { href: () => sectionHref("data", null, null, { import: "folder" }), icon: "upload" },
  measure: { href: () => sectionHref("data", null, null, { import: "folder" }), icon: "upload" },
  current: { href: () => sectionHref("data", null, null, { import: "folder" }), icon: "upload" },
  label: { href: () => sectionHref("label"), icon: "tag" },
  keep: { href: () => sectionHref("label"), icon: "tag" },
  goal: { href: (projectId) => modelsHref(projectId, "train"), icon: "sparkle" },  // a learning: the icon of Learn in Data
  review: { href: () => sectionHref("label", null, null, { segment: "review" }), icon: "tag" },
  ready: { href: (projectId) => modelsHref(projectId, "train"), icon: "sparkle" },
  done: { href: (projectId) => modelsHref(projectId, "train"), icon: "sparkle" },
  version: { href: (projectId) => modelsHref(projectId, "versions"), icon: "models" },
  versions: { href: (projectId) => modelsHref(projectId, "versions"), icon: "models" },
  unmeasured: { href: () => sectionHref("evaluate"), icon: null },
  learning: { href: (projectId) => modelsHref(projectId, "runs"), icon: "models" },
};

/**
 * Build the one button of a step, named like what it does: import the images, label, review the suggestions, learn,
 * make the version current. The other areas stay in the sidebar.
 * @param {string} step - the step (see `pickNextStep`), not "classes".
 * @param {string} projectId - the project.
 * @param {Object} counts - the numbers (`toReview` and `firstVersion` are named in the words; `learnLabel`, when
 *   set, names the learning as the learn button of Data does).
 * @returns {HTMLElement} the link.
 */
function stepLink(step, projectId, counts) {
  const link = STEP_LINKS[step];
  const learns = LEARN_STEPS.has(step) && counts.learnLabel;  // the words of the learn button of Data
  const words = learns || t(`ui.next.${step}.action`, { review: formatNumber(counts.toReview ?? 0), model: counts.firstVersion ?? 1 });
  return el("a", { class: "btn btn-primary", href: link.href(projectId) }, link.icon ? icon(link.icon) : null, words);
}

/** The steps whose button starts a learning (named as the learn button of Data names it, when it is known). */
const LEARN_STEPS = new Set(["goal", "ready", "done"]);

/**
 * Build the second button of a step: "Keep labeling" next to a learning that can start before every image is labeled,
 * "Suggest on the new images" while labeling goes on and the version that writes the suggestions has not seen them.
 * @param {string} step - the step (see `pickNextStep`).
 * @param {Object} counts - the numbers (`suggest`, when set, names the current version and the images it has not seen).
 * @param {Function} onSuggest - called when "Suggest on the new images" is pressed.
 * @returns {HTMLElement|null} the button, or null when the step has only one.
 */
function secondAction(step, counts, onSuggest) {
  if (step === "goal") {
    return el("a", { class: "btn btn-secondary", href: sectionHref("label") }, icon("tag"), t("ui.next.keep.action"));
  }
  return step === "keep" && counts.suggest ? suggestButton(counts.suggest, onSuggest) : null;
}

/** The steps whose sentence names the images kept to measure when there are some (`ui.next.<step>.text_references`). */
const REFERENCE_STEPS = new Set(["keep", "version"]);

/** The steps that follow a learning with no current version: the band says how good the newest version is. */
const RESULT_STEPS = new Set(["version", "versions"]);

/**
 * Say how good a version is in one sentence, with a link to Evaluate: its main metric with the 95% interval (a plain
 * value for several classes per image) and the images kept to measure it, or that there is not enough to measure it
 * yet.
 * @param {Object} card - the version card (`number`, `measure`).
 * @returns {HTMLElement} the paragraph.
 */
function resultLine(card) {
  const primary = primaryOf(card.measure);
  const measured = measureStatus(card.measure) === "measured" && primary.estimate;
  const plain = measured && primary.plain;
  const words = plain
    ? t("ui.next.result.measured_plain", { model: card.number, metric: t(primary.key), value: formatDecimal(primary.estimate.value), n: formatNumber(primary.n) })
    : measured
    ? t("ui.next.result.measured", {
        model: card.number,
        metric: t(primary.key),
        value: formatDecimal(primary.estimate.value),
        low: formatDecimal(primary.estimate.low),
        high: formatDecimal(primary.estimate.high),
        n: formatNumber(primary.n),
      })
    : t("ui.next.result.not_enough", { model: card.number });
  return el("p", { class: "next-step-result" }, `${words} `, el("a", { href: sectionHref("evaluate"), text: t("ui.next.result.evaluate") }));
}

/**
 * Tell which version of the sentences of the next step a project needs.
 * @param {{type: string, multi_label: boolean}} project - the project, with the type worked on.
 * @returns {string} "boxes", "shapes", "multi" (a classification where an image can have several classes) or "".
 */
function typeKind(project) {
  if (BOX_TYPES.has(project.type)) {
    return "boxes";
  }
  if (SHAPE_TYPES.has(project.type)) {
    return "shapes";
  }
  return project.type === "classification" && project.multi_label ? "multi" : "";
}

/**
 * Draw the next step: a band with the title, one sentence and the buttons.
 * @param {HTMLElement} host - the element to fill.
 * @param {Object} data - what the band needs.
 * @param {Object} data.counts - the numbers (see `pickNextStep`), and `firstVersion`, the number of the first version
 *   (the sentence that asks to make the only version current names it).
 * @param {string} data.kind - "boxes" or "shapes" for a type whose sentences speak of boxes or regions and not of a class,
 *   "multi" for a classification where an image can have several classes, else "".
 * @param {string} data.projectId - the project (for the link to its versions).
 * @param {Object|null} data.newest - the card of the newest version (null when none): after a learning with no current
 *   version, the band says how good it is.
 * @param {Function} data.onAddClasses - called when "Add classes" is pressed.
 * @param {Function} data.onResume - called when "Resume learning" is pressed (the step of a paused learning).
 * @param {Function} data.onSuggest - called when "Suggest on the new images" is pressed (offered while labeling goes
 *   on, when `counts.suggest` names the version that writes the suggestions and the images it has not seen).
 */
function drawNextStep(host, { counts, kind, projectId, newest, onAddClasses, onResume, onSuggest }) {
  const step = pickNextStep(counts);
  const learningJob = step === "learning" ? counts.learningJob ?? null : null;  // named as Activity names it
  const work = labelableImages(counts.images, counts.references);
  const boxed = kind && KIND_STEP_TEXTS[kind].has(step) ? `_${kind}` : REFERENCE_STEPS.has(step) && counts.references > 0 ? "_references" : "";
  const withImages = step === "classes" && counts.images > 0 ? "_images" : "";  // the images are there: the text ends at the classes
  const text = t(`ui.next.${step}.text${boxed}${withImages}`, {
    count: counts.images,
    labeled: formatNumber(counts.labeled),
    total: formatNumber(work),
    all: formatNumber(counts.images),
    references: formatNumber(counts.references),
    summary: step === "keep" || step === "goal" ? labeledSummary(counts.images, counts.labeled, counts.references) : progressSentence(counts.labeled, work),
    left: formatNumber(Math.max(0, work - counts.labeled)),
    percent: formatPercent(progressFraction(counts.labeled, work)),
    review: formatNumber(counts.toReview ?? 0),
    model: counts.firstVersion ?? 1,
  });
  const action = step === "classes"
    ? el("button", { type: "button", class: "btn btn-primary", onclick: onAddClasses }, icon("plus"), t("ui.next.add_classes"))
    : step === "paused"
    ? el("button", { type: "button", class: "btn btn-primary", onclick: onResume }, icon("sparkle"), t("ui.learn.resume"))
    : stepLink(step, projectId, counts);
  host.hidden = false;
  host.replaceChildren(
    el(
      "div",
      { class: "next-step-text" },
      el("span", { class: "next-step-label", id: "next-step-label", text: t("ui.next.title") }),
      el("h2", { class: "section-title", id: "next-step-title", text: learningJob ? jobName(learningJob) : t(`ui.next.${step}.title`) }),
      el("p", { text }),
      learningJob ? el("p", { class: "muted", id: "next-step-progress", text: jobProgress(learningJob) }) : null,
      newest && RESULT_STEPS.has(step) ? resultLine(newest) : null,
    ),
    el("div", { class: "next-step-actions" }, action, secondAction(step, counts, onSuggest)),
  );
  host.setAttribute("aria-labelledby", "next-step-label next-step-title");
}

/**
 * Build the tile of the labeled images: the ones a person labeled out of the ones a person can label, as Data, the
 * tasks and the Projects list count them, with the images kept to measure in a note when there are some.
 * @param {Object} counts - `images`, `labeled` and `references`.
 * @param {number} work - the images a person can label.
 * @returns {HTMLElement} the tile.
 */
function labeledMetric(counts, work) {
  const note = counts.references > 0 ? t("ui.data.count.references", { number: formatNumber(counts.references) }) : null;
  return metric(t("ui.next.stat.labeled"), `${formatNumber(counts.labeled)} / ${formatNumber(work)}`, progressBar(counts.labeled, work), note);
}

/**
 * Draw the numbers of the project (the images, the labeled ones, the classes and, for a type of boxes, the complete
 * images when they are not the labeled ones again; a project with no images or no classes leaves its tile out).
 * @param {HTMLElement} host - the `dl` to fill.
 * @param {Object} counts - `images`, `labeled`, `references`, `classes`, `tasks` and `complete` (null for a type
 *   without boxes). The labeled tile counts against the images a person can label, as Label, Data and the jobs do.
 */
function drawMetrics(host, counts) {
  const work = labelableImages(counts.images, counts.references);
  host.hidden = false;
  host.replaceChildren(
    metric(t("ui.next.stat.images"), formatNumber(counts.images)),
    ...(counts.images > 0 ? [labeledMetric(counts, work)] : []),  // no bar of 0 / 0 for a project with no images
    ...(counts.classes > 0 ? [metric(t("ui.next.stat.classes"), formatNumber(counts.classes))] : []),  // "No classes yet" says it once
    ...(counts.complete === null || counts.complete === counts.labeled ? [] : [metric(t("ui.next.stat.complete"), formatNumber(counts.complete), null, t("ui.next.stat.complete_hint"))]),
  );
}

/**
 * Open the Data page on a task.
 * @param {string} projectId - the project.
 * @param {string} taskId - the task to show.
 */
function showTask(projectId, taskId) {
  requestTask(projectId, taskId);
  window.location.hash = sectionHref("data");
}

/**
 * Build the row of a task in the summary. The images kept to measure are said once on the page, in the labeled tile;
 * the row says them only for a task made of nothing else, which has no Label button (nothing there to label).
 * @param {Object} task - the task as the API gave it.
 * @param {string} projectId - the project.
 * @returns {HTMLElement} the `<tr>`.
 */
function taskRow(task, projectId) {
  const work = labelableImages(task.images, task.references ?? 0);
  return el(
    "tr",
    {},
    el("th", { scope: "row", class: "cell-name", text: task.name }),
    imagesCell(task.images),
    el("td", { class: "num", text: formatNumber(task.jobs) }),
    el(
      "td",
      { class: "cell-progress" },
      progressBar(task.labeled, work, task.name),
      el("span", { class: "progress-text", text: work > 0 ? progressSentence(task.labeled, work) : labeledSummary(task.images, task.labeled, task.references ?? 0) }),
    ),
    el(
      "td",
      { class: "col-actions" },
      el(
        "div",
        { class: "task-actions" },
        el("button", { type: "button", class: "btn btn-link btn-sm", "aria-label": t("ui.tasks.show_named", { name: task.name }), text: t("ui.tasks.show"), onclick: () => showTask(projectId, task.id) }),
        taskLabelButton(task),
      ),
    ),
  );
}

/**
 * Draw the tasks of the project as a small table with how much of each is labeled.
 * @param {HTMLElement} host - the element to fill.
 * @param {Object} data - what the section needs.
 * @param {Array<Object>} data.tasks - the tasks as the API gave them.
 * @param {string} data.projectId - the project.
 */
function drawTasks(host, { tasks, projectId }) {
  host.hidden = false;
  host.replaceChildren(
    el("div", { class: "section-head" }, el("h2", { class: "section-title", text: t("ui.tasks.title") }), el("span", { class: "count", text: formatNumber(tasks.length) })),
    el("p", { class: "muted", text: t("ui.tasks.what") }),
    tasks.length === 0
      ? el("p", { class: "muted", text: t("ui.tasks.none") })
      : el(
          "div",
          { class: "table-frame table-scroll" },
          el(
            "table",
            { class: "table tasks-table", "aria-label": t("ui.tasks.title") },
            tableHead([
              { text: t("ui.project.col.task") },
              { text: t("ui.projects.col.images"), num: true },
              { text: t("ui.project.col.jobs"), num: true },
              { text: t("ui.project.col.progress") },
              { text: t("ui.projects.col.actions"), hidden: true },
            ]),
            el("tbody", {}, ...tasks.map((task) => taskRow(task, projectId))),
          ),
        ),
  );
}

/**
 * Draw the classes of the type worked on with the images each one has; the list is edited in Settings (a link beside
 * the title, left out while there is no class: the next step adds the first ones).
 * @param {HTMLElement} host - the element to fill.
 * @param {Object} data - what the section needs.
 * @param {Array<{id: string, name: string, color: string}>} data.classes - the classes.
 * @param {Object<string, number>} data.counts - images per class id.
 */
function drawClasses(host, { classes, counts }) {
  host.hidden = false;
  host.replaceChildren(
    el(
      "div",
      { class: "section-head" },
      el("h2", { class: "section-title", text: t("ui.project.classes.title") }),
      // beside the title, as on the card "Progress"; with no class yet the next step already offers "Add classes"
      classes.length > 0 ? el("span", { class: "count", text: formatNumber(classes.length) }) : null,
      classes.length > 0 ? el("a", { class: "btn btn-link btn-sm", href: sectionHref("settings") }, t("ui.project.manage_classes")) : null,
    ),
    classes.length === 0
      ? el("p", { class: "muted", text: t("ui.project.classes.empty_overview") })
      : el(
          "ul",
          { class: "class-summary-list", "aria-label": t("ui.project.classes.title") },
          ...classes.map((item) =>
            el("li", {}, classSwatch(item), el("span", { class: "class-summary-name", text: shownClassName(item) }), el("span", { class: "num", text: formatNumber(counts[item.id] ?? 0) })),
          ),
        ),
  );
}

/**
 * Read the versions learned for the type and which one is current. A failure here leaves the next step as it is
 * without versions; it does not hide the rest of the page.
 * @param {Object} project - the project with its `type`.
 * @returns {Promise<{models: Array<Object>, current: number|null, suggesting: number|null}>} the version cards, the
 *   current number and the version the suggestions come from.
 */
async function readVersions(project) {
  try {
    const info = await api(`${typePath(project.id, project.type)}/models`, { quiet: true });  // the cards and the current number
    return { models: info.models ?? [], current: info.current ?? null, suggesting: info.suggesting ?? null };
  } catch {
    return { models: [], current: null, suggesting: null };
  }
}

/** The jobs that change what the next step says: a learning (and the embeddings it waits for) and a new suggestion. */
const PREDICT_KIND = "ml_predict";
const LEARNING = "learning";
const WORK_KINDS = { learn_and_suggest: LEARNING, ml_train: LEARNING, ml_embed: LEARNING, [PREDICT_KIND]: PREDICT_KIND };

/**
 * Tell which work of the type a queued job is.
 * @param {{kind: string, params: Object}} job - the job as the API gives it.
 * @param {string} type - the annotation type worked on.
 * @returns {string|null} `learning`, `ml_predict`, or null when the job is another work or of another type. The
 *   embeddings of a job name the job they belong to (`step_of`) and carry no type of their own.
 */
function workOf(job, type) {
  const params = job.params ?? {};
  const own = job.kind === "ml_embed" ? params.step_of : job.kind;
  const owner = job.kind === "ml_embed" ? params.learn_type : params.type;
  if (own === undefined || WORK_KINDS[own] === undefined || (owner !== undefined && owner !== type)) {
    return null;
  }
  return job.kind === "ml_embed" && own !== PREDICT_KIND && owner === undefined ? null : WORK_KINDS[own];
}
/**
 * Read the work of the type that is queued or running, and the learning that waits to be resumed.
 * @param {Object} project - the project with its `type`.
 * @param {boolean} [fresh] - true when the queue just changed: read the jobs again, do not share an earlier read.
 * @returns {Promise<{learning: boolean, predicting: boolean, key: string, job: Object|null, paused: Object|null}>}
 *   whether a learning runs, whether a new suggestion is being made, a key that changes when this work starts or ends
 *   (the page reads the summary again then), the job of the learning (the running one first), null when none waits or
 *   runs, and the paused learning that can go on (`findPausedJob`), null when there is none.
 */
export async function readActiveWork(project, fresh = false) {
  let jobs = [];
  try {
    jobs = await projectJobs(project.id, fresh);
  } catch {
    return { learning: false, predicting: false, key: "", job: null, paused: null };
  }
  const paused = await findPausedJob(project.id, (job) => workOf(job, project.type) === LEARNING, Promise.resolve(jobs));
  const active = jobs.filter((job) => ["queued", "running"].includes(job.state) && workOf(job, project.type) !== null);
  const learning = active.filter((job) => workOf(job, project.type) === LEARNING).sort((a, b) => (a.state === "running" ? -1 : 0) - (b.state === "running" ? -1 : 0));
  return { learning: learning.length > 0, predicting: active.some((job) => workOf(job, project.type) === PREDICT_KIND), key: active.map((job) => job.id).join(","), job: learning[0] ?? null, paused };
}

/**
 * Find the newest version of the type.
 * @param {{models: Object[]}} versions - the versions of the type.
 * @returns {Object|null} the card with the highest number, null when there is none.
 */
function newestVersion({ models }) {
  return models.reduce((best, card) => (best === null || card.number > best.number ? card : best), null);
}

/**
 * Tell whether the current version has a measure.
 * @param {{models: Object[], current: number|null}} versions - the versions of the type and the current number.
 * @returns {boolean} false when the current version ended without a measure (true when none is current).
 */
function versionMeasured({ models, current }) {
  const card = models.find((model) => model.number === current);
  return card === undefined || measureStatus(card.measure) === "measured";
}

/**
 * Replace the parts of the page by the notice of a damaged file of the project.
 * @param {Array<HTMLElement|undefined>} hidden - the parts to empty and hide (a page may not have all of them).
 * @param {HTMLElement} host - where the notice goes.
 * @param {Object} data - what the notice needs (see `drawDamagedProject`).
 */
function showDamaged(hidden, host, data) {
  for (const part of hidden) {
    if (part) {
      part.hidden = true;
      part.replaceChildren();
    }
  }
  drawDamagedProject(host, data);
}

/**
 * Fill the parts of the project pages.
 * @param {Object} places - where each part goes.
 * @param {HTMLElement} places.nextStep - the next-step band.
 * @param {HTMLElement} places.metrics - the numbers.
 * @param {HTMLElement} places.types - the types section.
 * @param {HTMLElement} places.tasks - the tasks section.
 * @param {HTMLElement} places.classes - the classes summary.
 * @param {HTMLElement} [places.labels] - the card "Labels" (person versus suggestion).
 * @param {HTMLElement} [places.progress] - the card "Progress" (the goal per class).
 * @param {Object} project - the project with `typeList`, `type` and `classes` (see `withTypes`).
 * @param {Object} hooks - what the page does for the buttons.
 * @param {Function} hooks.onAddClasses - focus the field to add a class.
 * @param {Function} hooks.onTypeAdded - called after a type was added to the project or changed (the page reads it
 *   again).
 * @param {Function} hooks.onTrashed - called after a project with a damaged file was moved to the trash.
 * @returns {Promise<string>} resolves when the parts are drawn (a failure to read is shown as a toast) with the key of
 *   the work that was running (see `readActiveWork`).
 */
export async function mountProjectSummary({ nextStep, metrics, labels, progress, types, tasks, classes }, project, { onAddClasses, onTypeAdded, onTrashed }) {
  let list = [];
  let catalogue = [];
  let summary = { per_class: {}, teaching_per_class: {}, reference: { total: 0 } };
  let versions = { models: [], current: null };
  let marks = null;
  let goalInfo = { goal: 10, pace: null };
  let work = { learning: false, predicting: false, key: "", job: null, paused: null };
  try {
    [{ tasks: list }, catalogue, summary, versions, marks, goalInfo, work] = await Promise.all([
      api(`/api/projects/${project.id}/tasks?type=${encodeURIComponent(project.type)}`, { quiet: true }),
      loadCatalogue().catch(() => []),
      api(`${typePath(project.id, project.type)}/labels/summary`, { quiet: true }),
      readVersions(project),
      readMarks(project.id, project.type).catch(() => null),
      readGoal(project),
      readActiveWork(project),
    ]);
  } catch (error) {
    const file = damagedFile(error);
    if (file !== null) {
      showDamaged([nextStep, metrics, labels, progress, types, classes], tasks, { project, file, onTrashed });  // no counts that say it is empty
      return "";
    }
    report(error);
  }
  const counts = summary.per_class;
  const teaching = summary.teaching_per_class;  // what the goal counts: the images learning uses
  const references = summary.reference.total;
  const images = list.reduce((sum, task) => sum + task.images, 0);
  const current = project.typeList.find((item) => item.id === project.type);
  // a type of boxes also counts the images marked complete (they teach what is background)
  const complete = BOX_TYPES.has(project.type) ? (summary.complete ?? 0) : null;
  const waiting = summary.suggestions ?? null;  // what the card "Labels" counts
  const numbers = { classes: project.classes.length, images, labeled: current?.labeled ?? 0, references, tasks: list.length, complete, toReview: waiting?.to_review ?? 0, toLabel: waiting?.to_label ?? 0, versions: versions.models.length, goalReached: goalReached(project, project.classes, teaching, goalInfo.goal), firstVersion: versions.models[0]?.number, hasCurrent: versions.current !== null, measured: versionMeasured(versions), learning: work.learning, learningJob: work.job, paused: work.paused !== null };
  const answering = versions.models.find((model) => model.number === answeringVersion(versions));
  if (answering && answersImages(answering) && numbers.toLabel > 0) {
    numbers.suggest = { model: answering.number, count: numbers.toLabel, running: work.predicting };  // the answering version has not seen these images
  }
  if (LEARN_TYPES.has(project.type)) {
    numbers.learnLabel = examplesLabel(project.type, counts, project.classes.find((item) => item.reserved)?.id ?? null, numbers.labeled);
  }
  drawNextStep(nextStep, { counts: numbers, kind: typeKind(project), projectId: project.id, newest: newestVersion(versions), onAddClasses, onResume: () => resumeJob(work.paused.id).then(onTypeAdded, () => undefined), onSuggest: (model) => suggestOnNew(typePath(project.id, project.type), model).then(onTypeAdded, () => undefined) });
  drawMetrics(metrics, numbers);
  if (labels) {
    drawLabels(labels, images > 0 ? waiting : null, project.id, images > 0 ? markRows(marks, project, labelsRow) : [], versions.models.length > 0);
  }
  if (progress) {
    const unlabeled = Math.max(0, labelableImages(images, references) - numbers.labeled);
    drawGoalCard(progress, { project, classes: project.classes, counts: teaching, unlabeled, kept: references, ...goalInfo });
  }
  drawTypes(types, {
    project,
    images,
    catalogue,
    onAdd: (type) => addType(project.id, type, onTypeAdded),
    onChange: (type) => changeTypeDialog(project, type, onTypeAdded),
    onMultiLabel: (multiLabel) => saveMultiLabel(project.id, multiLabel, onTypeAdded),
  });
  drawTasks(tasks, { tasks: list, projectId: project.id });
  if (progress && project.classes.length > 0) {
    classes.hidden = true;  // the card "Progress" lists the classes
    classes.replaceChildren();
  } else {
    drawClasses(classes, { classes: project.classes, counts });
  }
  return work.key;
}
