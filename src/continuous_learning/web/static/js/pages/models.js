/**
 * The Models page of a project (`#/p/<id>/models/<tab>`): Train (the picker and the run that goes on), Runs (the
 * trainings with their charts) and Versions (the table of versions, their cards, Make current, Compare, Predict
 * and Export). The markup is `<template id="view-models">` in `index.html`; this module reads what
 * the screens need (the project and its type, the families, the devices, the examples, the runs) and mounts the tabs.
 * The tab is in the address (a click on a tab is a step of the history, so Back, a reload and a shared link come to the
 * same tab); the one used last is remembered per project for the address without a tab.
 * @module pages/models
 */

import { createRunList } from "../components/run-list.js";
import { createRunsFeed } from "../components/runs-feed.js";
import { createTrainPanel } from "../components/train-panel.js";
import { drawTypeSoon, isTypeSoon } from "../components/type-soon.js";
import { createVersionList } from "../components/version-list.js";
import { api, errorText } from "../shell/api.js";
import { currentProject, setCurrentProject } from "../shell/current-project.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { learnsKind, visibleFamilies } from "../shell/families.js";
import { startLoading } from "../shell/loading.js";
import { findActiveJob, projectJobs } from "../shell/poll.js";
import { MODELS_TABS, modelsHref, parseHash, readQuery } from "../shell/routes.js";
import { readSetting, writeSetting } from "../shell/store.js";
import { chosenType, loadTypes, typePath } from "../shell/types.js";

const TRAIN_JOB = "ml_train";
const TAB_KEY = "models_tab_";
const TABS = MODELS_TABS;
const TAB_TEXT = { train: "ui.models.tab.train", runs: "ui.models.tab.runs", versions: "ui.models.tab.versions" };

/**
 * Read the project and its types. The two requests go out together (the types need only the id), so one round trip
 * is not waited for; a project whose types cannot be read is shown without its classes, as `withTypes` does.
 * @param {string} projectId - the project id.
 * @returns {Promise<Object>} the project with `typeList`, `type` and `classes`.
 */
async function readProject(projectId) {
  const [project, typeList] = await Promise.all([api(`/api/projects/${projectId}`, { quiet: true }), loadTypes(projectId).catch(() => [])]);
  const type = chosenType(projectId, typeList);
  return { ...project, typeList, type, classes: typeList.find((item) => item.id === type)?.classes ?? [] };
}

/**
 * Read everything the tabs need.
 * @param {Object} project - the project with its types (`readProject`).
 * @param {Array<Object>} families - the family catalogue, already read (it says whether the type can learn).
 * @returns {Promise<Object>} `{base, families, devices, info, current, reference, images, inProgress}`.
 */
async function loadModels(project, families) {
  const base = typePath(project.id, project.type);
  const quiet = { quiet: true };
  const [devices, info, current, summary] = await Promise.all([api("/api/devices", quiet), api(`${base}/models`, quiet), api(`${base}/models/current`, quiet), api(`${base}/labels/summary`, quiet).catch(() => null)]);
  return { base, families, devices, info, current: current.current, ...summaryNumbers(summary) };
}

/**
 * Take the numbers of the examples the Train panel shows from the summary of the labels.
 * @param {Object|null} summary - the answer of `GET .../labels/summary`, or null when it could not be read.
 * @returns {{reference: Object|null, images: number|null, inProgress: number, unlabeled: number|null}} the numbers.
 */
function summaryNumbers(summary) {
  return { reference: summary?.reference ?? null, images: summary?.total_images ?? null, inProgress: summary?.status?.in_progress ?? 0, unlabeled: summary === null ? null : summary.unlabeled ?? 0 };
}

/**
 * Read the classes and the numbers of the labels again and hand them to the panels together, so Train never draws a
 * mix of the new and the old ones. What could not be read stays as it was.
 * @param {Object} m - the state of the page (`base`, `project`, `ctx`).
 * @returns {Promise<Object|null>} the summary read, or null when it could not be read.
 */
async function readNumbers(m) {
  const { base, project, ctx } = m;
  try {
    const [summary, types] = await Promise.all([api(`${base}/labels/summary`, { quiet: true }), loadTypes(project.id)]);
    Object.assign(ctx, summaryNumbers(summary));
    project.classes = types.find((item) => item.id === project.type)?.classes ?? project.classes;
    return summary;
  } catch (error) {
    return null;  // what was shown stays
  }
}

/**
 * Pick a tab: show its panel and remember it.
 * @param {Object} s - the state of the strip: `{project, names, buttons, panels, onSelect}`.
 * @param {string} name - the tab.
 * @param {boolean} [focus] - move the focus to the tab (an arrow key moved here).
 */
function selectTab(s, name, focus = false) {
  for (const key of s.names) {
    const on = key === name;
    s.buttons.get(key).setAttribute("aria-selected", String(on));
    s.buttons.get(key).tabIndex = on ? 0 : -1;
    s.panels[key].hidden = !on;
  }
  writeSetting(TAB_KEY + s.project.id, name);
  if (focus) {
    s.buttons.get(name).focus();
  }
  s.onSelect(name);
}

/**
 * Build the tab strip and its panels.
 * @param {Object} project - the project.
 * @param {Object<string, HTMLElement>} panels - the panel of each tab.
 * @param {Function} onSelect - called with the name of the tab picked.
 * @returns {{element: HTMLElement, select: Function}} the strip and a function that picks a tab.
 */
function createTabs(project, panels, onSelect) {
  const s = { project, panels, onSelect, names: Object.keys(panels), buttons: new Map() };
  const { names, buttons } = s;
  const element = el("div", { class: "tabs models-tabs", role: "tablist", "aria-label": t("ui.models.tabs") });
  for (const name of names) {
    const button = el("button", { type: "button", class: "tab", role: "tab", id: `models-tab-${name}`, "aria-controls": `models-panel-${name}`, text: t(TAB_TEXT[name]), onclick: () => selectTab(s, name) });
    button.addEventListener("keydown", (event) => {
      const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
      const edge = { Home: 0, End: names.length - 1 }[event.key];
      if (step !== undefined || edge !== undefined) {
        event.preventDefault();
        selectTab(s, names[edge ?? (names.indexOf(name) + step + names.length) % names.length], true);
      }
    });
    buttons.set(name, button);
    panels[name].setAttribute("role", "tabpanel");
    panels[name].id = `models-panel-${name}`;
    panels[name].setAttribute("aria-labelledby", button.id);
    element.append(button);
  }
  return { element, select: (name, focus) => selectTab(s, name, focus) };
}

/**
 * Write the tab in the address. A click on a tab is a step of the history (Back returns to the tab before, which
 * redraws the page from its address); the tab the page opens with replaces the address it was given.
 * @param {string} projectId - the project.
 * @param {string} tab - the tab now open.
 * @param {boolean} opening - true while the page picks its first tab.
 */
function placeTab(projectId, tab, opening) {
  const query = opening ? readQuery(window.location.hash) : {};
  delete query.tab;  // an old address `?tab=runs` becomes `/runs`
  const wanted = modelsHref(projectId, tab, query);
  if (window.location.hash === wanted) {
    return;
  }
  window.history[opening ? "replaceState" : "pushState"](window.history.state, "", wanted);
}

/**
 * Read the versions again and repaint the three tabs.
 * @param {Object} m - the state of the page: `{base, project, ctx, feed, info, current, train, runs, versions}`.
 * @returns {Promise<void>} settles when the tabs are painted.
 */
async function reloadModels(m) {
  try {
    [m.info, m.current] = await Promise.all([api(`${m.base}/models`, { quiet: true }), api(`${m.base}/models/current`, { quiet: true }).then((answer) => answer.current)]);
  } catch (error) {
    /* what was shown stays */
  }
  const [, summary] = await Promise.all([m.feed.refresh(), readNumbers(m)]);
  m.train.repaint(summary);
  m.runs.repaint();
  m.versions.repaint();
}

/**
 * Name the newest job of the type and its state, so a change of the queue is seen in one comparison.
 * @param {Array<Object>} jobs - the jobs of the project, newest first.
 * @param {string} type - the annotation type shown.
 * @returns {{mark: string, job: Object|null}} the mark (`"j0012:running"`, "" for none) and the job.
 */
export function newestOfType(jobs, type) {
  const job = jobs.find((item) => item.params?.type === type) ?? null;
  return { mark: job ? `${job.id}:${job.state}` : "", job };
}

/**
 * Read the queue again when the Activity button read it: a job of the type made elsewhere (the terminal, the API,
 * another tab) that started or ended changes the page as one started here would. A training that starts gets its
 * card; a job that ended reads the runs and the versions again.
 * @param {Object} m - the state of the page (`mark`: the newest job of the type last seen, undefined before the first read).
 * @param {Object} project - the project (`id`, `type`).
 * @param {boolean} [fresh] - true when the queue just changed: the reading must not share an earlier answer.
 * @returns {Promise<void>} settles when the page followed the change.
 */
async function followQueue(m, project, fresh = false) {
  let found;
  try {
    found = newestOfType(await projectJobs(project.id, fresh), project.type);
  } catch (error) {
    return;  // the next reading of the queue tries again
  }
  const seen = m.mark;
  m.mark = found.mark;
  if (seen === undefined || seen === found.mark) {
    return;
  }
  if (found.job && ["queued", "running"].includes(found.job.state)) {
    await m.feed.refresh();  // the feed polls while it runs
    if (found.job.kind === TRAIN_JOB) {
      m.train.adopt(found.job);
    }
    return;
  }
  await reloadModels(m);
}

/**
 * Open a version on the Versions tab.
 * @param {Object} m - the state of the page.
 * @param {number} number - the version.
 */
function openVersion(m, number) {
  m.versions.open(number);
  m.tabs.select("versions", true);
}

/**
 * Open a run on the Runs tab.
 * @param {Object} m - the state of the page.
 * @param {string} job - the job id of the run.
 */
function openRun(m, job) {
  m.tabs.select("runs");
  m.runs.open(job);
}

/**
 * Mount the tabs of a project that was read.
 * @param {HTMLElement} root - the page.
 * @param {Object} project - the project with its types.
 * @param {Object} data - what `loadModels` read.
 * @param {AbortSignal} signal - aborted when the page is left.
 * @param {Function} restart - draws the page again (and the type switcher of the top bar).
 */
function mountModels(root, project, data, signal, restart) {
  const { base } = data;
  const feed = createRunsFeed({ base, signal });
  const panels = { train: el("div"), runs: el("div"), versions: el("div") };
  const m = { base, project, ctx: null, feed, info: data.info, current: data.current, tabs: null, train: null, runs: null, versions: null, mark: undefined };
  const ctx = {
    project, base, signal, feed, restart,
    families: data.families,
    devices: data.devices,
    reference: data.reference,
    images: data.images,
    inProgress: data.inProgress,
    unlabeled: data.unlabeled,
    info: () => m.info,
    current: () => m.current,
    reload: () => reloadModels(m),
    hasVersion: (number) => m.info.models.some((card) => card.number === number),
    openVersion: (number) => openVersion(m, number),
    openRuns: () => m.tabs.select("runs", true),
    openRun: (job) => openRun(m, job),
    openTrain: () => m.tabs.select("train", true),
  };
  m.ctx = ctx;
  const train = createTrainPanel(ctx);
  const runs = createRunList(ctx);
  const versions = createVersionList(ctx);
  Object.assign(m, { train, runs, versions });
  panels.train.append(train.element);
  panels.runs.append(runs.element);
  panels.versions.append(versions.element);
  let opening = true;  // the tab the address or the memory gives is written over the address; a click is a new step
  const tabs = createTabs(project, panels, (name) => placeTab(project.id, name, opening));
  m.tabs = tabs;
  root.querySelector("#models-body").replaceChildren(tabs.element, panels.train, panels.runs, panels.versions);
  const asked = parseHash(window.location.hash).tab;
  const saved = asked ?? readSetting(TAB_KEY + project.id, "train");
  // the tab remembered is Versions while the type has none (another type had some, or they were deleted): Train
  const empty = !asked && saved === "versions" && data.info.models.length === 0;
  tabs.select(TABS.includes(saved) && !empty ? saved : "train");
  const deepRun = readQuery(window.location.hash).run ?? null;  // #/p/<id>/models?run=<job> opens that run
  const deepVersion = Number(readQuery(window.location.hash).version ?? 0);  // #/p/<id>/models?version=<n> opens it
  if (deepRun) {
    tabs.select("runs");
  } else if (deepVersion > 0) {
    tabs.select("versions");
  }
  opening = false;
  // the Versions tab read what it shows when it was built and does not use the feed: only the two other tabs repaint
  feed.refresh().then(() => {
    train.repaint();
    runs.repaint();
    if (deepRun) {
      runs.open(deepRun);
    } else if (deepVersion > 0) {
      versions.open(deepVersion);
    }
  });
  // a training that was started before this page was drawn (a reload, or a visit to another screen) keeps its card,
  // keeps Train disabled and, when it ends, the versions are read again
  findActiveJob(project.id, (job) => job.kind === TRAIN_JOB && job.params.type === project.type).then((job) => {
    if (job && !signal.aborted) {
      train.adopt(job);
    }
  });
  followQueue(m, project);  // the first reading only takes the mark
  document.addEventListener("cl:queue", () => followQueue(m, project, true), { signal });
}

/**
 * Read the versions of the project, then mount the tabs (or draw the notice when the type cannot learn yet).
 * @param {Object} page - `{root, body, shown, signal, restart, stopLoading}` of the page being shown.
 * @param {Array} answer - `[project, families answer]`.
 * @returns {Promise<void>} settles when the page is drawn.
 */
async function drawPage(page, [project, answer]) {
  const { root, body, shown, signal } = page;
  const families = visibleFamilies(answer);
  if (!learnsKind(families, project.type)) {  // no learning family for the type: its models route is not called
    if (!signal.aborted) {
      page.stopLoading();
      body.replaceChildren(drawTypeSoon(shown.id, "models"));
    }
    return;
  }
  const data = await loadModels(project, families);
  if (signal.aborted) {
    return;
  }
  page.stopLoading();
  mountModels(root, project, data, signal, page.restart);
}

/**
 * Show why the page could not be drawn.
 * @param {Object} page - `{root, body, shown, signal, restart, stopLoading}` of the page being shown.
 * @param {Error} error - what went wrong.
 */
function failPage(page, error) {
  const { root, body, shown } = page;
  if (page.signal.aborted) {
    return;
  }
  if (error.status === 404 && error.code === "project_not_found") {
    setCurrentProject(null);
    return;
  }
  page.stopLoading();
  body.replaceChildren();
  if (isTypeSoon(error)) {  // models of this type come later: a notice with links, not an error
    body.append(drawTypeSoon(shown.id, "models"));
    return;
  }
  root.querySelector("#models-error-text").textContent = errorText(error);
  root.querySelector("#models-error").hidden = false;
}

/**
 * Show the Models page.
 * @param {HTMLElement} root - the element that holds the cloned `view-models` template.
 * @param {Function} restart - draws the page again (the type or the project changed).
 * @returns {Function} stops what the page started (the polling).
 */
export function showModels(root, restart) {
  const controller = new AbortController();
  const { signal } = controller;
  const shown = currentProject();
  document.addEventListener("cl:project", () => {
    if ((currentProject()?.id ?? null) !== (shown?.id ?? null)) {
      restart();
    }
  }, { signal });
  const body = root.querySelector("#models-body");
  // the shape of the tab is drawn at once (the page is empty until the data comes); the tabs replace it when they are ready
  const expected = parseHash(window.location.hash).tab ?? readSetting(TAB_KEY + shown.id, "train");
  const stopLoading = startLoading(body, TABS.includes(expected) && expected !== "train" ? "rows" : "train", restart, 0);
  const page = { root, body, shown, signal, restart, stopLoading };
  Promise.all([readProject(shown.id), api("/api/families", { quiet: true })])
    .then((answer) => drawPage(page, answer))
    .catch((error) => failPage(page, error));
  return () => {
    stopLoading();
    controller.abort();
  };
}
