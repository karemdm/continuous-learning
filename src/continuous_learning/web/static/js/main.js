/**
 * Entry point of the interface: starts the theme, the texts, the shell (sidebar, top bar, shortcuts) and the router.
 *
 * The address picks the page. Application pages: `#/projects`, `#/activity`, `#/settings` and `#/settings/trash`. A project has its own pages under
 * `#/p/<id>/<section>` (overview, data, label[/<task>/<job>], models, evaluate, settings); the old addresses
 * (`#/data`, `#/label/<task>/<job>`, `#/projects/<id>`) are rewritten to these using the project opened last
 * (see `shell/routes.js`). The section sets `data-area` on `<body>`, which only tints the navigation icon and marker.
 *
 * Only the shell and the Projects page load with the application: every other page (and the components it
 * uses) is read with `import()` the first time its address opens, so the first screen draws without the rest; the
 * modules of that page, listed by the server in the page, are then asked for at once.
 * @module main
 */

import { newProjectDialog } from "./components/project-dialogs.js";
import { showStorage } from "./components/storage-card.js";
import { showLearningPace } from "./components/learning-pace.js";
import { offerTrash, showTrash, showTrashCount } from "./components/trash-page.js";
import { showTemplates } from "./components/template-list.js";
import { showProjects } from "./pages/projects.js";
import { initActivity } from "./shell/activity.js";
import { beginLoad, errorText } from "./shell/api.js";
import { currentProject, lastProjectId, openProject } from "./shell/current-project.js";
import { closeOpenDialog } from "./shell/dialog.js";
import { declareHotkeys, hotkeysEnabled, initHotkeys, registerHotkey, setHotkeysEnabled } from "./shell/hotkeys.js";
import { LABEL_KEYS, WIDGET_KEYS } from "./shell/key-catalog.js";
import { currentLanguage, initI18n, setLanguage, t, translateDom } from "./shell/i18n.js";
import { dataShape, startLoading } from "./shell/loading.js";
import { legacyRedirect, parseHash, projectHref } from "./shell/routes.js";
import { initSidebar, updateSidebar } from "./shell/sidebar.js";
import { showHelp } from "./shell/help-dialog.js";
import { showPalette } from "./shell/palette.js";
import { showKeymap } from "./shell/keymap-settings.js";
import { TAB_EVENT, loadWhenShown, showSettingsSections } from "./components/settings-sections.js";
import { showShortcuts } from "./shell/shortcuts-dialog.js";
import { applyTheme, currentTheme, initTheme } from "./shell/theme.js";
import { drawBreadcrumb, drawTypeSwitcher, initTopbar, settingsTabName, syncMenu } from "./shell/topbar.js";
import { dismissActionToasts, showToast } from "./shell/toast.js";
import { initTooltips } from "./shell/tooltip.js";

const view = document.getElementById("view");
/** The key to press after `g` for the sections that have one. */
const GO_KEYS = { overview: "KeyO", data: "KeyD", label: "KeyL", models: "KeyM", evaluate: "KeyE", settings: "KeyS" };
/** The shape of the placeholder shown while the project of a section is read (`shell/loading.js`). */
const SECTION_SHAPES = { overview: "cards", settings: "cards", data: "tiles", label: "stage", models: "train", evaluate: "cards" };
/** The template of each section of a project. */
const SECTION_VIEWS = { overview: "view-project", settings: "view-project", data: "view-data", label: "view-label", models: "view-models", evaluate: "view-evaluate" };
/** The pages read when their address first opens (`import()` keeps one once read), under the static folder. */
const PAGE_MODULES = {
  "view-project": "js/pages/project.js",
  "view-data": "js/pages/data.js",
  "view-label": "js/pages/label.js",
  "view-models": "js/pages/models.js",
  "view-evaluate": "js/pages/evaluate.js",
  "view-activity": "js/pages/activity.js",
};
/** The static folder of this build (main.js is in its `js/`). */
const STATIC_ROOT = new URL("../", import.meta.url);
let pagePreload = null;  // the modules of each page, as the server wrote them in the page (read once)
let leavePage = null;  // stops what the page on screen started (the Data page polls and listens)
let stopPlaceholder = null;  // stops the placeholder of the render under way, so a later render can stop it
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
 * @returns {Function} stops what the page listens to (called when the page is left).
 */
function bindSettings(page) {
  const stop = new AbortController();
  for (const chip of page.querySelectorAll("[data-theme-choice]")) {
    chip.addEventListener("click", () => applyTheme(chip.dataset.themeChoice));
  }
  for (const chip of page.querySelectorAll("[data-lang-choice]")) {
    chip.addEventListener("click", () => chooseLanguage(chip.dataset.langChoice));
  }
  page.querySelector("#hotkeys-enabled").addEventListener("change", (event) => {
    setHotkeysEnabled(event.target.checked);
  });
  showSettingsSections(page);
  // a tab reads its data when it is first in view, not when the page opens
  loadWhenShown(page, ["shortcuts"], () => showKeymap(page.querySelector("#keymap-card"), stop.signal));
  loadWhenShown(page, ["templates"], () => showTemplates(page.querySelector("#templates-card"), stop.signal));
  loadWhenShown(page, ["storage", "components"], () => {
    showStorage(page.querySelector("#storage-card"), page.querySelector("[data-components-body]"), stop.signal);
  });
  loadWhenShown(page, ["general"], () => showLearningPace(page.querySelector("#pace-card")));
  showTrashCount(page);  // the badge of the Trash tab does not wait for the tab
  loadWhenShown(page, ["trash"], () => showTrash(page, stop.signal));
  return () => stop.abort();
}

/**
 * Give the title of a page of the app settings: the name of the tab and then "App settings", or only the second for
 * General.
 * @param {string|null} tab - the tab of the address.
 * @returns {string} the title.
 */
function settingsTitle(tab) {
  const app = t("ui.nav.app_settings");
  const name = settingsTabName(tab);
  return name === "" ? app : `${name} · ${app}`;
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
    name = settingsTitle(route.tab);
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
 * Draw the parts of the shell that follow the route and the current project: navigation, breadcrumb, title. While
 * the project of the address is still being read they already point to it, without a name, never to the one before.
 */
function drawChrome() {
  const name = route.kind === "project" && currentProject()?.id === route.projectId ? currentProject().name : "";
  document.body.dataset.area = route.kind === "project" ? route.section : ["settings", "activity"].includes(route.kind) ? route.kind : "projects";
  updateSidebar({ kind: route.kind, projectId: route.projectId, section: route.section, name });
  drawBreadcrumb(route, name);
  updateTitle();
}

/**
 * Show the page named by the address.
 * @param {boolean} moveFocus - move the focus to the page title (after a click or a shortcut, not at start).
 * @returns {Promise<void>} resolves when the page is drawn.
 */
async function renderRoute(moveFocus) {
  const turn = ++renderCount;
  beginLoad();
  leavePage?.();
  leavePage = null;
  stopPlaceholder?.();  // a render left behind must not draw its placeholder over the page of this one
  stopPlaceholder = null;
  normalizeAddress();
  route = parseHash(window.location.hash);
  let failure = null;
  let opened = null;  // what `openProject` gave, for a page of a project
  if (route.kind === "project") {
    importPage(SECTION_VIEWS[route.section])?.catch(() => undefined);  // read along with the project
    // the shape of what is coming stays until the project and the script of the page are read: after 150 ms over the
    // page before it (a quick change shows none), at once over the start text of a reload
    stopPlaceholder = startLoading(view, route.section === "data" ? dataShape(route.query.tab) : SECTION_SHAPES[route.section], () => renderRoute(false), view.querySelector(".boot-loading") ? 0 : undefined);
    if (currentProject()?.id !== route.projectId) {
      drawChrome();  // another project is read first: the sidebar, the breadcrumb and the title already follow the address
    }
    opened = await openProject(route.projectId);
    if (turn !== renderCount) {
      return;  // the person went elsewhere while the project was read (the next render stopped the placeholder)
    }
    if (!opened.found) {
      failure = opened.error;
      route = { ...route, kind: failure === null ? "not-found" : "offline" };  // only a 404 says the project is gone
    }
  }
  drawChrome();

  const id = { projects: "view-projects", activity: "view-activity", settings: "view-settings", "not-found": "view-notfound", offline: "view-offline" }[route.kind] ?? SECTION_VIEWS[route.section];
  const module = await readPage(id, turn);  // before the page is drawn: its template alone is a bare title
  if (turn === renderCount) {  // drawn with the page, so both share one read of the types
    stopPlaceholder?.();
    drawTypeSwitcher(route.kind === "project" ? route.projectId : null, () => renderRoute(false));
  }
  if (module === null) {
    return;  // the person went elsewhere while the page was read, or it could not be read (said on the page)
  }
  const page = document.createElement("div");
  page.className = "view-page";
  page.append(document.getElementById(id).content.cloneNode(true));
  view.replaceChildren(page);
  if (id === "view-notfound") {
    page.querySelector("#notfound-text").textContent = t("ui.notfound.body");
    offerTrash(page.querySelector("#notfound-trash"), route.projectId);
  } else if (id === "view-offline") {
    page.querySelector("#offline-text").textContent = errorText(failure);
  }
  for (const button of page.querySelectorAll("[data-retry]")) {
    button.addEventListener("click", () => renderRoute(true));  // the address is read again: the project, then its section
  }
  translateDom(page);
  startPage(id, page, module, opened?.project ?? null);
  syncControls();
  if (moveFocus) {
    view.querySelector("h1")?.focus();
  }
}

/**
 * Read the module of a page; the first time, ask at once for every module it imports (the list the server wrote in
 * the page), instead of the browser finding them one level of imports at a time.
 * @param {string} id - the id of the template of the page.
 * @returns {Promise<Object>|null} the module, or null for the pages that come with the shell.
 */
function importPage(id) {
  const path = PAGE_MODULES[id];
  if (path === undefined) {
    return null;
  }
  pagePreload ??= JSON.parse(document.getElementById("page-modules")?.textContent || "{}");
  for (const module of pagePreload[path] ?? []) {
    const link = document.createElement("link");
    link.rel = "modulepreload";
    link.href = new URL(module, STATIC_ROOT).href;
    document.head.append(link);
  }
  delete pagePreload[path];  // asked for once: `import()` keeps what was read
  return import(new URL(path, STATIC_ROOT).href);
}

/**
 * Read the module of a page the first time it opens; when it cannot be read (the app stopped), say so like a
 * project that cannot be read, with Try again.
 * @param {string} id - the id of the template of the page.
 * @param {number} turn - the number of the render that asked for it.
 * @returns {Promise<Object|null>} the module (an empty one for the pages that come with the shell), or null
 *   when the person went elsewhere meanwhile or it could not be read.
 */
async function readPage(id, turn) {
  try {
    const module = await (importPage(id) ?? {});
    return turn === renderCount ? module : null;
  } catch (error) {
    if (turn === renderCount) {
      const page = document.createElement("div");
      page.className = "view-page";
      page.append(document.getElementById("view-offline").content.cloneNode(true));
      view.replaceChildren(page);
      translateDom(page);
      page.querySelector("#offline-text").textContent = t("ui.error.network");
      page.querySelector("[data-retry]")?.addEventListener("click", () => renderRoute(true));
    }
    return null;
  }
}

/**
 * Start the script of the page on screen; `leavePage` stops what it started when the person leaves.
 * @param {string} id - the id of the template of the page.
 * @param {HTMLElement} page - the page, a copy of the template.
 * @param {Object} module - the module of the page (see `readPage`).
 * @param {Object|null} project - the project as the API gave it just now, for the Overview, Settings and Data (or
 *   null).
 */
function startPage(id, page, module, project) {
  if (id === "view-projects") {
    showProjects(page).then(updateTitle);
  } else if (id === "view-project") {
    module.showProject(page, route.projectId, route.section, project);
  } else if (id === "view-data") {
    leavePage = module.showData(page, () => renderRoute(false), project);
  } else if (id === "view-label") {
    leavePage = module.showLabel(page, () => renderRoute(false), route.scope);
  } else if (id === "view-models") {
    leavePage = module.showModels(page, () => renderRoute(false));
  } else if (id === "view-evaluate") {
    leavePage = module.showEvaluate(page, () => renderRoute(false));
  } else if (id === "view-activity") {
    leavePage = module.showActivityPage(page);
  } else if (id === "view-settings") {
    leavePage = bindSettings(page);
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
 * `m`, `e` or `s` opens a section of the project, and some commands have no key (Projects, Activity, New project, Import,
 * Learn from examples, App settings, Trash, Help).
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
  registerHotkey({
    id: "activity.running",
    codes: ["KeyQ"],
    alt: true,
    label: "Alt + Q",
    description: () => t("ui.hotkeys.running"),
    handler: () => document.getElementById("activity-button")?.click(),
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
    ["go.activity", () => t("ui.hotkeys.goto", { area: t("ui.activity.label") }), () => { window.location.hash = "#/activity"; }],
    ["project.new", () => t("ui.projects.new"), newProject],
    ["project.import", () => t("ui.data.import"), () => goTo("data"), inProject],
    ["go.app_settings", () => t("ui.hotkeys.goto", { area: t("ui.nav.app_settings") }), () => { window.location.hash = "#/settings"; }],
    ["go.trash", () => t("ui.hotkeys.goto", { area: t("ui.trash.title") }), () => { window.location.hash = "#/settings/trash"; }],
    ["help.open", () => t("ui.help.title"), showHelp],
  ];
  for (const [id, description, handler, when = null] of keyless) {
    registerHotkey({ id, label: "", description, handler, when });
  }
  declareHotkeys(WIDGET_KEYS);  // the keys of the map, the errors, Compare and the batch sample, answered where they are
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
  document.addEventListener(TAB_EVENT, () => {
    route = parseHash(window.location.hash);  // a tab of the app settings replaced the address without a hashchange
    drawChrome();
  });
  document.addEventListener("cl:types", (event) => drawTypeSwitcher(event.detail.projectId, () => renderRoute(false)));
  document.addEventListener("cl:language", () => {
    syncControls();
    drawChrome();
    // these pages are drawn by scripts from the data, so they are drawn again (Models keeps its tab and its run); Data and Label follow the language themselves
    if (["projects", "activity", "not-found", "offline"].includes(route.kind) || (route.kind === "project" && ["overview", "settings", "models", "evaluate"].includes(route.section))) {
      renderRoute(false);
    } else if (route.kind === "project") {
      drawTypeSwitcher(route.projectId, () => renderRoute(false));  // Data and Label keep their page: the switcher of the top bar is drawn again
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
