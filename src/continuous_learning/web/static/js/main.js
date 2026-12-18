/**
 * Entry point of the interface: starts the theme, the texts, the shell (sidebar, top bar, shortcuts) and the router.
 *
 * The address picks the page. Application pages: `#/projects`, `#/activity`, `#/settings` and `#/settings/trash`. A project has its own pages under
 * `#/p/<id>/<section>` (overview, data, label[/<task>/<job>], models, evaluate, settings); the old addresses
 * (`#/data`, `#/label/<task>/<job>`, `#/projects/<id>`) are rewritten to these using the project opened last
 * (see `shell/routes.js`). The section sets `data-area` on `<body>`, which only tints the navigation icon and marker.
 * @module main
 */

import { newProjectDialog } from "./components/project-dialogs.js";
import { showStorage } from "./components/storage-card.js";
import { showLearningPace } from "./components/learning-pace.js";
import { showTrash } from "./components/trash-page.js";
import { showTemplates } from "./components/template-list.js";
import { showData } from "./pages/data.js";
import { showEvaluate } from "./pages/evaluate.js";
import { showLabel } from "./pages/label.js";
import { showModels } from "./pages/models.js";
import { showProject } from "./pages/project.js";
import { showActivityPage } from "./pages/activity.js";
import { showProjects } from "./pages/projects.js";
import { initActivity } from "./shell/activity.js";
import { errorText } from "./shell/api.js";
import { currentProject, lastProjectId, openProject } from "./shell/current-project.js";
import { closeOpenDialog } from "./shell/dialog.js";
import { declareHotkeys, hotkeysEnabled, initHotkeys, registerHotkey, setHotkeysEnabled } from "./shell/hotkeys.js";
import { LABEL_KEYS } from "./shell/key-catalog.js";
import { currentLanguage, initI18n, setLanguage, t, translateDom } from "./shell/i18n.js";
import { startLoading } from "./shell/loading.js";
import { legacyRedirect, parseHash, projectHref } from "./shell/routes.js";
import { initSidebar, updateSidebar } from "./shell/sidebar.js";
import { showHelp } from "./shell/help-dialog.js";
import { showPalette } from "./shell/palette.js";
import { showKeymap } from "./shell/keymap-settings.js";
import { showSettingsSections } from "./components/settings-sections.js";
import { showShortcuts } from "./shell/shortcuts-dialog.js";
import { applyTheme, currentTheme, initTheme } from "./shell/theme.js";
import { drawBreadcrumb, drawTypeSwitcher, initTopbar, syncMenu } from "./shell/topbar.js";
import { dismissActionToasts, showToast } from "./shell/toast.js";
import { initTooltips } from "./shell/tooltip.js";

const view = document.getElementById("view");
/** The key to press after `g` for the sections that have one. */
const GO_KEYS = { overview: "KeyO", data: "KeyD", label: "KeyL", models: "KeyM", evaluate: "KeyE" };
/** The shape of the placeholder shown while the project of a section is read (`shell/loading.js`). */
const SECTION_SHAPES = { overview: "cards", settings: "cards", data: "tiles", label: "stage", models: "train", evaluate: "cards" };
/** The template of each section of a project. */
const SECTION_VIEWS = { overview: "view-project", settings: "view-project", data: "view-data", label: "view-label", models: "view-models", evaluate: "view-evaluate" };
let leavePage = null;  // stops what the page on screen started (the Data page polls and listens)
let renderCount = 0;   // numbers the renders, so an answer that arrives after the person left draws nothing
let route = parseHash("");

/**
 * Rewrite an old or incomplete address to the new one, without adding a step to the history.
 */
function normalizeAddress() {
  const target = legacyRedirect(window.location.hash, lastProjectId());
  if (target !== null) {
    window.history.replaceState(null, "", target);
  }
}

/**
 * Update the controls that show the theme and the language (menu and Settings page) and the shortcuts checkbox.
 */
function syncControls() {
  syncMenu();
  const theme = currentTheme();
  const language = currentLanguage();
  for (const chip of view.querySelectorAll("[data-theme-choice]")) {
    chip.setAttribute("aria-pressed", String(chip.dataset.themeChoice === theme));
  }
  for (const chip of view.querySelectorAll("[data-lang-choice]")) {
    chip.setAttribute("aria-pressed", String(chip.dataset.langChoice === language));
  }
  const checkbox = document.getElementById("hotkeys-enabled");
  if (checkbox) {
    checkbox.checked = hotkeysEnabled();
  }
}

/**
 * Change the language. The interface re-renders in the new language, so no notice is shown.
 * @param {string} code - "pt" or "en".
 */
async function chooseLanguage(code) {
  try {
    await setLanguage(code);
  } catch (error) {
    showToast(t("ui.error.network"), { kind: "error" });
  }
}

/**
 * Connect the controls of the application Settings page.
 * @param {HTMLElement} page - the page.
 */
function bindSettings(page) {
  for (const chip of page.querySelectorAll("[data-theme-choice]")) {
    chip.addEventListener("click", () => applyTheme(chip.dataset.themeChoice));
  }
  for (const chip of page.querySelectorAll("[data-lang-choice]")) {
    chip.addEventListener("click", () => chooseLanguage(chip.dataset.langChoice));
  }
  page.querySelector("#hotkeys-enabled").addEventListener("change", (event) => {
    setHotkeysEnabled(event.target.checked);
  });
  page.querySelector("#show-shortcuts").addEventListener("click", showShortcuts);
  showKeymap(page.querySelector("#keymap-card"));
  showTemplates(page.querySelector("#templates-card"));
  showStorage(page.querySelector("#storage-card"), page.querySelector("[data-components-body]"));
  showSettingsSections(page);
  showLearningPace(page.querySelector("#pace-card"));
}

/**
 * Set the title of the browser tab: "<section> · <project>" inside a project, else the name of the page. While the
 * project of the address is still being read the title is the section alone, never the name of the project before it.
 */
function updateTitle() {
  let name = t("area.projects");
  if (route.kind === "activity") {
    name = t("ui.activity.label");
  } else if (route.kind === "settings") {
    name = route.tab === "trash" ? t("ui.trash.title") : t("ui.nav.app_settings");
  } else if (route.kind === "project") {
    const known = currentProject()?.id === route.projectId ? currentProject().name : "";
    name = known === "" ? t(`area.${route.section}`) : `${t(`area.${route.section}`)} · ${known}`;
  } else if (route.kind === "not-found") {
    name = t("ui.notfound.title");
  } else if (route.kind === "offline") {
    name = t("ui.offline.title");
  }
  document.title = t("ui.page_title", { area: name });
}

/**
 * Draw the parts of the shell that follow the route and the current project: navigation, breadcrumb, title.
 */
function drawChrome() {
  const name = route.kind === "project" ? (currentProject()?.name ?? "") : "";
  document.body.dataset.area = route.kind === "project" ? route.section : ["settings", "activity"].includes(route.kind) ? route.kind : "projects";
  updateSidebar({ kind: route.kind, projectId: route.projectId, section: route.section, name });
  drawBreadcrumb(route, name);
  updateTitle();
}

/**
 * Fill the page of a section that has no screen yet: its name, one honest sentence, and where to work meanwhile.
 * @param {HTMLElement} page - the page.
 */
function fillComingNext(page) {
  const { section, projectId } = route;
  page.querySelector("h1").dataset.i18n = `area.${section}`;
  page.querySelector("[data-soon-text]").dataset.i18n = `ui.soon.${section}`;
  page.querySelector(".empty-icon").append(document.querySelector(`#project-nav [data-nav="${section}"] svg`).cloneNode(true));
  page.querySelector("[data-soon-link]").setAttribute("href", projectHref(projectId, "label"));
}

/**
 * Show the page named by the address.
 * @param {boolean} moveFocus - move the focus to the page title (after a click or a shortcut, not at start).
 * @returns {Promise<void>} resolves when the page is drawn.
 */
async function renderRoute(moveFocus) {
  const turn = ++renderCount;
  leavePage?.();
  leavePage = null;
  normalizeAddress();
  route = parseHash(window.location.hash);
  let failure = null;
  if (route.kind === "project") {
    // a project that is not the current one is read first: the title is already the new section's, and the page shows
    // the shape of what is coming (after 150 ms) instead of the page before it
    const waiting = currentProject()?.id === route.projectId ? null : startLoading(view, SECTION_SHAPES[route.section], () => renderRoute(false));
    if (waiting !== null) {
      updateTitle();
    }
    const opened = await openProject(route.projectId);
    waiting?.();
    if (turn !== renderCount) {
      return;  // the person went elsewhere while the project was read
    }
    if (!opened.found) {
      failure = opened.error;
      route = { ...route, kind: failure === null ? "not-found" : "offline" };  // only a 404 says the project is gone
    }
  }
  drawChrome();
  drawTypeSwitcher(route.kind === "project" ? route.projectId : null, () => renderRoute(false));

  const settingsView = route.tab === "trash" ? "view-trash" : "view-settings";
  const id = { projects: "view-projects", activity: "view-activity", settings: settingsView, "not-found": "view-notfound", offline: "view-offline" }[route.kind] ?? SECTION_VIEWS[route.section];
  const page = document.createElement("div");
  page.className = "view-page";
  page.append(document.getElementById(id).content.cloneNode(true));
  view.replaceChildren(page);
  if (id === "view-soon") {
    fillComingNext(page);
  } else if (id === "view-notfound") {
    page.querySelector("#notfound-text").textContent = t("ui.notfound.body");
  } else if (id === "view-offline") {
    page.querySelector("#offline-text").textContent = errorText(failure);
  }
  for (const button of page.querySelectorAll("[data-retry]")) {
    button.addEventListener("click", () => renderRoute(true));  // the address is read again: the project, then its section
  }
  translateDom(page);
  if (id === "view-projects") {
    showProjects(page).then(updateTitle);
  } else if (id === "view-project") {
    showProject(page, route.projectId, route.section);
  } else if (id === "view-data") {
    leavePage = showData(page, () => renderRoute(false));
  } else if (id === "view-label") {
    leavePage = showLabel(page, () => renderRoute(false), route.scope);
  } else if (id === "view-models") {
    leavePage = showModels(page, () => renderRoute(false));
  } else if (id === "view-evaluate") {
    leavePage = showEvaluate(page, () => renderRoute(false));
  } else if (id === "view-activity") {
    leavePage = showActivityPage(page);
  } else if (id === "view-settings") {
    bindSettings(page);
  } else if (id === "view-trash") {
    showTrash(page);
  }
  syncControls();
  if (moveFocus) {
    view.querySelector("h1")?.focus();
  }
}

/**
 * Tell whether a project is open: its commands (go to Data, Label...) are offered only then, not on the Projects page,
 * where they would open the project used last without saying so.
 * @returns {boolean} true on a page of a project, of the application Settings or of Activity once a project is known.
 */
function inProject() {
  return parseHash(window.location.hash).kind !== "projects" && lastProjectId() !== null;
}

/**
 * Go to a section of the current project (used by the shortcuts).
 * @param {string} section - one of the sections.
 */
function goTo(section) {
  const id = currentProject()?.id ?? lastProjectId();
  if (id !== null) {
    window.location.hash = projectHref(id, section);
  }
}

/**
 * Open the dialog of a new project and, once it is made, its Overview (the command of the palette).
 */
function newProject() {
  newProjectDialog((project) => {
    showToast(t("ui.project.created_toast", { name: project.name }), { kind: "ok" });
    openProject(project.id);
  });
}

/**
 * Register the commands of the application (each has an `id`, so the shortcuts list, the command palette and the
 * keys share one registry): Ctrl or Command + K opens the palette, `?` lists the shortcuts, `g` then `o`, `d`, `l`,
 * `m` or `e` opens a section of the project, and some commands have no key (Projects, Activity, New project, Import, Learn and suggest, Settings, Help).
 */
function registerShortcuts() {
  registerHotkey({
    id: "palette.open",
    codes: ["KeyK"],
    mod: true,
    label: "Ctrl / ⌘ + K",
    description: () => t("ui.palette.open"),
    handler: () => showPalette(),
  });
  registerHotkey({
    id: "shortcuts.show",
    title: () => t("ui.hotkeys.show_list"),
    codes: ["Slash"],
    shift: true,
    byKey: true,
    label: "?",
    description: () => t("ui.hotkeys.help"),
    handler: showShortcuts,
  });
  for (const [section, code] of Object.entries(GO_KEYS)) {
    registerHotkey({
      id: `go.${section}`,
      after: "KeyG",
      codes: [code],
      label: `g ${code.slice(-1).toLowerCase()}`,
      when: inProject,
      description: () => t("ui.hotkeys.goto", { area: t(`area.${section}`) }),
      handler: () => goTo(section),
    });
  }
  const keyless = [
    ["go.projects", () => t("ui.hotkeys.goto", { area: t("area.projects") }), () => { window.location.hash = "#/projects"; }],
    ["go.project_settings", () => t("ui.hotkeys.goto", { area: t("area.settings") }), () => goTo("settings"), inProject],
    ["go.activity", () => t("ui.hotkeys.goto", { area: t("ui.activity.label") }), () => { window.location.hash = "#/activity"; }],
    ["project.new", () => t("ui.projects.new"), newProject],
    ["project.import", () => t("ui.data.import"), () => goTo("data"), inProject],
    ["project.learn", () => t("ui.learn.button"), () => goTo("models"), inProject],
    ["go.app_settings", () => t("ui.hotkeys.goto", { area: t("ui.nav.app_settings") }), () => { window.location.hash = "#/settings"; }],
    ["help.open", () => t("ui.help.title"), showHelp],
  ];
  for (const [id, description, handler, when = null] of keyless) {
    registerHotkey({ id, label: "", description, handler, when });
  }
  declareHotkeys(LABEL_KEYS);  // the keys of Label are known to Settings before Label is opened (listed last)
}

/**
 * Start the interface.
 */
async function boot() {
  initTheme();
  try {
    await initI18n();
  } catch (error) {
    /* the texts of the server-written page stay; the keys show where a text is missing */
  }
  initSidebar();
  initTopbar();
  initActivity();
  initTooltips();
  registerShortcuts();
  initHotkeys();
  document.addEventListener("cl:theme", syncControls);
  document.addEventListener("cl:project", drawChrome);
  document.addEventListener("cl:language", () => {
    syncControls();
    drawChrome();
    // these pages are drawn by scripts from the data, so they are drawn again (Models keeps its tab and its run); Data and Label follow the language themselves
    const trash = route.kind === "settings" && route.tab === "trash";
    if (trash || ["projects", "activity", "not-found", "offline"].includes(route.kind) || (route.kind === "project" && ["overview", "settings", "models", "evaluate"].includes(route.section))) {
      renderRoute(false);
    }
  });
  let screenPath = screenOf(window.location.hash);
  window.addEventListener("hashchange", () => {
    closeOpenDialog();  // Back or Forward must not leave a dialog of the old page over the new one
    const next = screenOf(window.location.hash);
    if (next !== screenPath) {
      dismissActionToasts();  // an Undo belongs to the screen it was offered on
      screenPath = next;
    }
    renderRoute(true);
  });
  renderRoute(false);
}

/**
 * Name the screen of an address: the project and the section, without the task, the job or the query.
 * @param {string} hash - `window.location.hash`.
 * @returns {string} for example "#/p/p0001/label".
 */
function screenOf(hash) {
  return hash.split("?")[0].split("/").slice(0, 4).join("/");
}

boot();
