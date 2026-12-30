/**
 * The pages of one project that are about the project itself. Overview (`#/p/<id>/overview`) shows the name and
 * description, the next step with the buttons to open Data and Label, four numbers, the tasks and the classes. Settings
 * (`#/p/<id>/settings`) shows the general facts with the edit action, the annotation types, the panel to manage
 * the classes of the type worked on, the labeling instructions, the thresholds of the geometry checks (with a type of shapes) and, last, the
 * danger zone with Delete.
 *
 * The markup is `<template id="view-project">` in `index.html` (the `data-section` of the page picks the panels
 * that show); this module fills it.
 * @module pages/project
 */

import { mountCurationLink } from "../components/curation/curation-link.js";
import { mountCheckSettings } from "../components/check-settings.js";
import { mountClassPanel } from "../components/class-panel.js";
import { deleteProjectDialog } from "../components/project-delete.js";
import { editProjectDialog } from "../components/project-dialogs.js";
import { mountProjectInstructions } from "../components/project-instructions.js";
import { mountProjectSummary, readActiveWork } from "../components/project-summary.js";
import { api, errorText } from "../shell/api.js";
import { currentProject, setCurrentProject } from "../shell/current-project.js";
import { el } from "../shell/dom.js";
import { formatDate } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { jobProgress } from "../shell/job-names.js";
import { startLoading } from "../shell/loading.js";
import { projectHref, readQuery, withQueryKey } from "../shell/routes.js";
import { withTypes } from "../shell/types.js";

/**
 * Fill the header of the page and the facts of Settings.
 * @param {HTMLElement} root - the page.
 * @param {Object} project - the project with its types (see `withTypes`).
 * @param {string} section - "overview" or "settings".
 */
function fillHeader(root, project, section) {
  const q = (selector) => root.querySelector(selector);
  const types = project.typeList.map((type) => t(`ui.type.${type.id}.chip`)).join(", ");
  const dates = `${t("ui.project.created", { date: formatDate(project.created) })} · ${t("ui.project.updated", { date: formatDate(project.updated) })}`;
  if (section === "settings") {
    q("#project-title").textContent = t("area.settings");  // the breadcrumb names the project
  } else {
    q("#project-title").textContent = project.name;
    q("#project-context").textContent = [project.description, types].filter(Boolean).join(" · ");  // no placeholder for a missing description
  }
  q("#project-context").hidden = section === "settings";
  q("#project-facts").replaceChildren(
    ...[
      [t("ui.project.facts.name"), project.name],
      [t("ui.project.facts.description"), project.description || t("ui.project.no_description")],
      [t("ui.project.facts.dates"), dates],
    ].flatMap(([label, value]) => [el("dt", { text: label }), el("dd", { text: value })]),
  );
  q("#project-general").hidden = false;
  q("#project-danger").hidden = false;
}

/**
 * Scroll to the field that adds a class and put the cursor in it.
 * @param {HTMLElement} root - the page.
 */
function focusClassField(root) {
  const field = root.querySelector("#class-name");
  field.scrollIntoView({ block: "center" });
  field.focus();
}

/**
 * Draw the next step, the types and the tasks of the project as it is in `s.project`.
 * @param {Object} s - the state of the page: `{root, section, project}`.
 * @returns {Promise<void>} resolves when they are drawn.
 */
async function showSummary(s) {
  const q = (selector) => s.root.querySelector(selector);
  mountCurationLink(q("#curation-link"), s.project);  // one line, only when a leak is found
  s.work = await mountProjectSummary(
    { nextStep: q("#next-step"), metrics: q("#project-metrics"), labels: q("#project-labels"), progress: q("#project-progress"), types: q("#project-types"), tasks: q("#project-tasks"), classes: q("#project-classes") },
    s.project,
    { onAddClasses: () => addClasses(s), onTypeAdded: () => typeAdded(s), onTrashed: leaveProject },
  );
}

/**
 * Read the types and their counts again and draw the summary.
 * @param {Object} s - the state of the page.
 * @returns {Promise<void>} resolves when it is drawn.
 */
async function refreshSummary(s) {
  s.project = await withTypes(s.project);
  return showSummary(s);
}

/**
 * Open the field that adds classes (the classes are managed in Settings, which opens on the field).
 * @param {Object} s - the state of the page.
 */
function addClasses(s) {
  if (s.section !== "settings") {
    window.location.hash = projectHref(s.project.id, "settings", null, null, { focus: "classes" });
    return;
  }
  focusClassField(s.root);
}

/**
 * Draw the page again after the types of the project changed (one added or changed), and tell the top bar, whose
 * type switcher lists them.
 * @param {Object} s - the state of the page.
 * @returns {Promise<void>} resolves when the page is drawn.
 */
async function typeAdded(s) {
  s.project = await withTypes(s.project);
  document.dispatchEvent(new CustomEvent("cl:types", { detail: { projectId: s.project.id } }));
  draw(s);
}

/**
 * Draw everything that depends on the annotation type in use: the classes panel (Settings) and the next step,
 * the types and the tasks.
 * @param {Object} s - the state of the page.
 * @returns {Promise<void>} resolves when the summary is drawn.
 */
async function draw(s) {
  const { root } = s;
  const q = (selector) => root.querySelector(selector);
  fillHeader(root, s.project, s.section);
  if (s.section !== "settings") {
    return showSummary(s);
  }
  const panel = q("#class-panel");
  const first = panel.hidden;
  if (first) {
    q("#project-danger").hidden = true;  // the sections below the types wait for them, so nothing moves under the pointer
  }
  await showSummary(s);  // draws Annotation types, which sit above the classes
  if (!root.isConnected) {
    return;  // the person already went elsewhere
  }
  q("#project-danger").hidden = false;
  panel.hidden = false;
  mountClassPanel(panel, s.project, () => refreshSummary(s));
  mountProjectInstructions(q("#project-instructions"), s.project);
  mountCheckSettings(q("#project-checks"), s.project);  // the thresholds of the geometry checks, with a type of shapes
  if (first && readQuery(window.location.hash).focus === "classes") {  // "Add classes" of the Overview, once
    window.history.replaceState(null, "", withQueryKey(window.location.hash, "focus", ""));
    focusClassField(root);
  }
}

/**
 * Go to the Projects list.
 * @returns {Promise<void>} resolves once the address changed and the screen reacted to it.
 */
function goToProjects() {
  return new Promise((resolve) => {
    window.addEventListener("hashchange", () => resolve(), { once: true });
    window.location.hash = "#/projects";
  });
}

/**
 * Leave a project that is deleted, or that is no longer there: forget it and go to the list.
 * @returns {Promise<void>} resolves when the list is shown.
 */
function leaveProject() {
  setCurrentProject(null);
  return goToProjects();
}

/**
 * Draw the summary again when a learning or a suggestion of the project starts or ends, as the activity reads the
 * queue (the next step says what runs), and move the line of a running learning on meanwhile. It stops once the page
 * is left.
 * @param {Object} s - the state of the page.
 */
function followWork(s) {
  const stop = new AbortController();
  document.addEventListener(
    "cl:queue",
    async () => {
      if (!s.root.isConnected) {
        stop.abort();
        return;
      }
      const work = await readActiveWork(s.project, true);
      const line = s.root.querySelector("#next-step-progress");
      if (work.key !== s.work) {
        refreshSummary(s);
      } else if (line && work.job) {
        line.textContent = jobProgress(work.job);  // the step, its count and the time left move on as Activity's
      }
    },
    { signal: stop.signal },
  );
}

/**
 * Show a page of the project named by the address.
 * @param {HTMLElement} root - the element that holds the cloned `view-project` template.
 * @param {string} id - the project id taken from the address.
 * @param {string} section - "overview" or "settings".
 * @param {Object|null} opened - the project as the API gave it just now (`openProject`), or null to read it.
 * @returns {Promise<void>} resolves when the page shows the project (or the reason it cannot).
 */
export async function showProject(root, id, section, opened) {
  root.dataset.section = section;
  // the name of the project is known when it is the current one: the title is there at once, the cards come after
  const known = currentProject()?.id === id ? currentProject().name : "";
  root.querySelector("#project-title").textContent = section === "settings" ? t("area.settings") : known;
  root.querySelector("#project-context").textContent = section === "settings" ? known : "";
  const stopLoading = startLoading(root.querySelector("#project-loading"), "cards", () => window.location.reload(), 0);
  let project;
  try {
    project = await withTypes(opened ?? (await api(`/api/projects/${id}`, { quiet: true })));
    if (!root.isConnected) {
      stopLoading();
      return;  // the person already went elsewhere
    }
  } catch (error) {
    stopLoading();
    root.querySelector("#project-title").textContent = t("ui.notfound.title");
    root.querySelector("#project-error-text").textContent = errorText(error);
    root.querySelector("#project-error").hidden = false;
    return;
  }
  const s = { root, section, project, work: "" };
  setCurrentProject(project);
  draw(s).finally(stopLoading);
  if (section === "overview") {
    followWork(s);
  }
  const q = (selector) => root.querySelector(selector);
  q("#project-edit").addEventListener("click", () =>
    editProjectDialog(
      s.project,
      "name",
      async (saved) => {
        s.project = await withTypes(saved);
        setCurrentProject(saved);
        fillHeader(root, s.project, section);
      },
      leaveProject,
    ),
  );
  q("#project-delete").addEventListener("click", () =>
    deleteProjectDialog(
      s.project,
      leaveProject,
      (restored) => {
        if (window.location.hash === "#/projects") {
          window.location.hash = projectHref(restored.id);  // Undo: back to the project it came from
        }
      },
    ),
  );
}
