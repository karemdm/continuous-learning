/**
 * The Models page of a project (`#/p/<id>/models`): Train (the picker and the run that goes on), Runs (the
 * trainings with their charts) and Versions (the table of versions, their cards, Make current, Compare, Predict
 * and Export). The markup is `<template id="view-models">` in `index.html`; this module reads what
 * the screens need (the project and its type, the families, the devices, the examples, the runs) and mounts the tabs.
 * Which tab was open is remembered per project, so Back and a new visit come to the same place.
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
import { findActiveJob } from "../shell/poll.js";
import { readQuery } from "../shell/routes.js";
import { readSetting, writeSetting } from "../shell/store.js";
import { chooseType, chosenType, loadTypes, typePath } from "../shell/types.js";

const TRAIN_JOB = "ml_train";
const TAB_KEY = "models_tab_";
const TABS = ["train", "runs", "versions"];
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
 * The placeholder shown while the page reads its data: grey bars in the shape of the tabs and of the tab that is
 * going to open (table rows for Runs and Versions; the picker and the side column for Train), so the screen is drawn
 * at once and the content takes their place when it arrives.
 * @param {string} [tab] - the tab that will open: "train", "runs" or "versions".
 * @returns {HTMLElement} the placeholder; its status is read once as "Loading".
 */
function loadingSkeleton(tab = "train") {
  const bar = (name) => el("span", { class: `skeleton ${name}`, "aria-hidden": "true" });
  const tabs = el("div", { class: "skeleton-tabs" }, bar("skeleton-tab"), bar("skeleton-tab"), bar("skeleton-tab"));
  if (tab !== "train") {
    return el("div", { class: "models-skeleton", role: "status" }, el("span", { class: "sr-only", text: t("ui.loading") }), tabs, el("div", { class: "skeleton-rows" }, ...Array.from({ length: 6 }, () => bar("skeleton-row"))));
  }
  return el(
    "div",
    { class: "models-skeleton", role: "status" },
    el("span", { class: "sr-only", text: t("ui.loading") }),
    tabs,
    el(
      "div",
      { class: "skeleton-layout" },
      el("div", { class: "skeleton-picker" }, bar("skeleton-line"), bar("skeleton-card"), bar("skeleton-card"), bar("skeleton-card")),
      el("div", { class: "skeleton-side" }, bar("skeleton-line"), bar("skeleton-line"), bar("skeleton-line"), bar("skeleton-button")),
    ),
  );
}

/**
 * Read everything the tabs need.
 * @param {Object} project - the project with its types (`readProject`).
 * @param {Array<Object>} families - the family catalogue, already read (it says whether the type can learn).
 * @returns {Promise<Object>} `{base, families, devices, info, current, reference, inProgress}`.
 */
async function loadModels(project, families) {
  const base = typePath(project.id, project.type);
  const quiet = { quiet: true };
  const [devices, info, current, summary] = await Promise.all([api("/api/devices", quiet), api(`${base}/models`, quiet), api(`${base}/models/current`, quiet), api(`${base}/labels/summary`, quiet).catch(() => null)]);
  return { base, families, devices, info, current: current.current, reference: summary?.reference ?? null, inProgress: summary?.status?.in_progress ?? 0 };
}

/**
 * Build the tab strip and its panels.
 * @param {Object} project - the project.
 * @param {Object<string, HTMLElement>} panels - the panel of each tab.
 * @param {Function} onSelect - called with the name of the tab picked.
 * @returns {{element: HTMLElement, select: Function}} the strip and a function that picks a tab.
 */
function createTabs(project, panels, onSelect) {
  const names = Object.keys(panels);
  const buttons = new Map();
  const element = el("div", { class: "tabs models-tabs", role: "tablist", "aria-label": t("ui.models.tabs") });

  /**
   * Pick a tab: show its panel and remember it.
   * @param {string} name - the tab.
   * @param {boolean} [focus] - move the focus to the tab (an arrow key moved here).
   */
  function select(name, focus = false) {
    for (const key of names) {
      const on = key === name;
      buttons.get(key).setAttribute("aria-selected", String(on));
      buttons.get(key).tabIndex = on ? 0 : -1;
      panels[key].hidden = !on;
    }
    writeSetting(TAB_KEY + project.id, name);
    if (focus) {
      buttons.get(name).focus();
    }
    onSelect(name);
  }

  for (const name of names) {
    const button = el("button", { type: "button", class: "tab", role: "tab", id: `models-tab-${name}`, "aria-controls": `models-panel-${name}`, text: t(TAB_TEXT[name]), onclick: () => select(name) });
    button.addEventListener("keydown", (event) => {
      const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
      if (step !== undefined) {
        event.preventDefault();
        select(names[(names.indexOf(name) + step + names.length) % names.length], true);
      }
    });
    buttons.set(name, button);
    panels[name].setAttribute("role", "tabpanel");
    panels[name].id = `models-panel-${name}`;
    panels[name].setAttribute("aria-labelledby", button.id);
    element.append(button);
  }
  return { element, select };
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
  let info = data.info;
  let current = data.current;
  const feed = createRunsFeed({ base, signal });
  const panels = { train: el("div"), runs: el("div"), versions: el("div") };
  let tabs = null;
  const ctx = {
    project, base, signal, feed,
    chooseType: (type) => {
      chooseType(project.id, type);
      restart();
    },
    families: data.families,
    devices: data.devices,
    reference: data.reference,
    inProgress: data.inProgress,
    info: () => info,
    current: () => current,
    reload: async () => {
      try {
        [info, current] = await Promise.all([api(`${base}/models`, { quiet: true }), api(`${base}/models/current`, { quiet: true }).then((answer) => answer.current)]);
      } catch (error) {
        /* what was shown stays */
      }
      await feed.refresh();
      train.repaint();
      runs.repaint();
      versions.repaint();
    },
    hasVersion: (number) => info.models.some((card) => card.number === number),
    openVersion: (number) => {
      versions.open(number);
      tabs.select("versions", true);
    },
    openRuns: () => tabs.select("runs", true),
    openRun: (job) => {
      tabs.select("runs");
      runs.open(job);
    },
    openTrain: () => tabs.select("train", true),
  };
  const train = createTrainPanel(ctx);
  const runs = createRunList(ctx);
  const versions = createVersionList(ctx);
  panels.train.append(train.element);
  panels.runs.append(runs.element);
  panels.versions.append(versions.element);
  tabs = createTabs(project, panels, () => undefined);
  root.querySelector("#models-body").replaceChildren(tabs.element, panels.train, panels.runs, panels.versions);
  const asked = readQuery(window.location.hash).tab;
  const saved = TABS.includes(asked) ? asked : readSetting(TAB_KEY + project.id, "train");
  tabs.select(TABS.includes(saved) ? saved : "train");
  const deepRun = readQuery(window.location.hash).run ?? null;  // #/p/<id>/models?run=<job> opens that run
  if (deepRun) {
    tabs.select("runs");
  }
  feed.refresh().then(() => {
    train.repaint();
    runs.repaint();
    versions.repaint();
    if (deepRun) {
      runs.open(deepRun);
    }
  });
  // a training that was started before this page was drawn (a reload, or a visit to another screen) keeps its card,
  // keeps Train disabled and, when it ends, the versions are read again
  findActiveJob(project.id, (job) => job.kind === TRAIN_JOB && job.params.type === project.type).then((job) => {
    if (job && !signal.aborted) {
      train.adopt(job);
    }
  });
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
  const failed = (error) => {
    body.replaceChildren();
    body.removeAttribute("aria-busy");
    if (isTypeSoon(error)) {  // models of this type come later: a notice with links, not an error
      body.append(drawTypeSoon(shown.id, "models"));
      return;
    }
    root.querySelector("#models-error-text").textContent = errorText(error);
    root.querySelector("#models-error").hidden = false;
  };
  // the page is drawn at once with its shape (skeleton rows); the tabs replace it when the data has arrived
  root.querySelector("#models-loading").hidden = true;
  body.setAttribute("aria-busy", "true");
  const expected = readQuery(window.location.hash).tab ?? readSetting(TAB_KEY + shown.id, "train");
  body.replaceChildren(loadingSkeleton(TABS.includes(expected) ? expected : "train"));
  Promise.all([readProject(shown.id), api("/api/families", { quiet: true })])
    .then(async ([project, answer]) => {
      root.querySelector("#models-project").textContent = project.name;
      const families = visibleFamilies(answer);
      if (!learnsKind(families, project.type)) {  // no learning family for the type: its models route is not called
        if (!signal.aborted) {
          body.removeAttribute("aria-busy");
          body.replaceChildren(drawTypeSoon(shown.id, "models"));
        }
        return;
      }
      const data = await loadModels(project, families);
      if (signal.aborted) {
        return;
      }
      body.removeAttribute("aria-busy");
      mountModels(root, project, data, signal, restart);
    })
    .catch((error) => {
      if (signal.aborted) {
        return;
      }
      if (error.status === 404 && error.code === "project_not_found") {
        setCurrentProject(null);
        return;
      }
      failed(error);
    });
  return () => controller.abort();
}
