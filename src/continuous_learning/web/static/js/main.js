/**
 * Entry point of the interface: starts the theme, the texts, the shortcuts and the area router.
 *
 * The shell has four areas in release 0.1 (Projects, Data, Label, Settings). The address (`#/projects`,
 * `#/data`, ...) picks the area; the area sets `data-area` on `<body>`, which switches the colours.
 * `#/projects/<id>` is the page of one project (still the Projects area).
 * @module main
 */

import { showData } from "./pages/data.js";
import { showProject } from "./pages/project.js";
import { showProjects } from "./pages/projects.js";
import { openDialog } from "./shell/dialog.js";
import { hotkeysEnabled, initHotkeys, listHotkeys, registerHotkey, setHotkeysEnabled } from "./shell/hotkeys.js";
import { LANGUAGES, currentLanguage, initI18n, setLanguage, t, translateDom } from "./shell/i18n.js";
import { THEMES, applyTheme, currentTheme, cycleTheme, initTheme } from "./shell/theme.js";
import { renderCurrentProject, renderProjectNote, restoreCurrentProject } from "./shell/current-project.js";
import { showToast } from "./shell/toast.js";

const AREAS = ["projects", "data", "label", "settings"];
const view = document.getElementById("view");
let leavePage = null;  // stops what the page on screen started (the Data page polls and listens)

/**
 * Read the address.
 * @returns {{area: string, projectId: string|null}} the area ("projects" when the address names none) and,
 *   for `#/projects/<id>`, the project id.
 */
function parseRoute() {
  const [name, id] = window.location.hash.replace(/^#\//, "").split("/");
  const area = AREAS.includes(name) ? name : "projects";
  return { area, projectId: area === "projects" && id ? id : null };
}

/**
 * Give the area named by the address.
 * @returns {string} one of AREAS.
 */
function areaFromHash() {
  return parseRoute().area;
}

/**
 * Show the shortcuts in a dialog.
 */
function showShortcuts() {
  const body = document.createElement("div");
  if (!hotkeysEnabled()) {
    const note = document.createElement("p");
    note.className = "muted";
    note.textContent = t("ui.hotkeys.off");
    body.append(note);
  }
  const list = document.createElement("dl");
  list.className = "shortcuts";
  for (const item of listHotkeys()) {
    const key = document.createElement("dt");
    const cap = document.createElement("kbd");
    cap.textContent = item.label;
    key.append(cap);
    const meaning = document.createElement("dd");
    meaning.textContent = item.description;
    list.append(key, meaning);
  }
  body.append(list);
  openDialog({ title: t("ui.hotkeys.title"), body });
}

/**
 * Update the buttons that show the theme and the language (labels, pressed state).
 */
function syncControls() {
  const theme = currentTheme();
  const themeName = t(`ui.theme.${theme}`);
  const themeButton = document.getElementById("theme-toggle");
  const themeLabel = t("ui.theme.button", { current: themeName });
  themeButton.setAttribute("aria-label", themeLabel);
  themeButton.setAttribute("title", themeLabel);

  const language = currentLanguage();
  const next = LANGUAGES[(LANGUAGES.indexOf(language) + 1) % LANGUAGES.length];
  const languageButton = document.getElementById("lang-toggle");
  const languageLabel = t("ui.language.button", { current: t(`ui.language.${language}`), next: t(`ui.language.${next}`) });
  languageButton.setAttribute("aria-label", languageLabel);
  languageButton.setAttribute("title", languageLabel);
  languageButton.querySelector(".lang-code").textContent = language.toUpperCase();

  for (const chip of document.querySelectorAll("[data-theme-choice]")) {
    chip.setAttribute("aria-pressed", String(chip.dataset.themeChoice === theme));
  }
  for (const chip of document.querySelectorAll("[data-lang-choice]")) {
    chip.setAttribute("aria-pressed", String(chip.dataset.langChoice === language));
  }
  const checkbox = document.getElementById("hotkeys-enabled");
  if (checkbox) {
    checkbox.checked = hotkeysEnabled();
  }
}

/**
 * Change the language and say so in a toast.
 * @param {string} code - "pt" or "en".
 */
async function chooseLanguage(code) {
  try {
    await setLanguage(code);
    showToast(t("ui.toast.language", { language: t(`ui.language.${code}`) }));
  } catch (error) {
    showToast(t("ui.error.network"), { kind: "error" });
  }
}

/**
 * Connect the controls of the Settings view.
 */
function bindSettings() {
  for (const chip of document.querySelectorAll("[data-theme-choice]")) {
    chip.addEventListener("click", () => applyTheme(chip.dataset.themeChoice));
  }
  for (const chip of document.querySelectorAll("[data-lang-choice]")) {
    chip.addEventListener("click", () => chooseLanguage(chip.dataset.langChoice));
  }
  document.getElementById("hotkeys-enabled").addEventListener("change", (event) => {
    setHotkeysEnabled(event.target.checked);
  });
  document.getElementById("show-shortcuts").addEventListener("click", showShortcuts);
}

/**
 * Set the title of the browser tab from the area (or the project name on a project page).
 */
function updateTitle() {
  const name = view.firstElementChild?.dataset.title;
  document.title = t("ui.page_title", { area: name ?? t(`area.${areaFromHash()}`) });
}

/**
 * Show the area named by the address.
 * @param {boolean} moveFocus - move the focus to the area title (after a click or a shortcut, not at start).
 */
function renderRoute(moveFocus) {
  const { area, projectId } = parseRoute();
  leavePage?.();
  leavePage = null;
  document.body.dataset.area = area;
  for (const link of document.querySelectorAll("[data-nav]")) {
    if (link.dataset.nav === area) {
      link.setAttribute("aria-current", "page");
    } else {
      link.removeAttribute("aria-current");
    }
  }

  const id = projectId
    ? "view-project"
    : { projects: "view-projects", settings: "view-settings", data: "view-data" }[area] ?? "view-soon";
  const content = document.getElementById(id).content.cloneNode(true);
  if (id === "view-soon") {
    content.querySelector("h1").dataset.i18n = `area.${area}`;
    const icon = document.querySelector(`[data-nav="${area}"] svg`).cloneNode(true);
    content.querySelector(".empty-icon").append(icon);
  }
  // every render gets its own wrapper, so an answer that arrives after the person left the page draws nowhere
  const page = document.createElement("div");
  page.className = "view-page";
  page.append(content);
  view.replaceChildren(page);
  translateDom(page);
  if (id === "view-projects") {
    showProjects(page).then(updateTitle);
  } else if (id === "view-project") {
    showProject(page, projectId).then(updateTitle);
  } else if (id === "view-data") {
    leavePage = showData(page, () => renderRoute(false));
  } else if (id === "view-settings") {
    bindSettings();
  } else {
    renderProjectNote(page.querySelector("#project-note"));
  }
  updateTitle();
  syncControls();
  if (moveFocus) {
    view.querySelector("h1").focus();
  }
}

/**
 * Go to an area (used by the shortcuts).
 * @param {string} area - one of AREAS.
 */
function goTo(area) {
  window.location.hash = `#/${area}`;
}

/**
 * Register the shortcuts: `?` lists them, `1` to `4` open the areas.
 */
function registerShortcuts() {
  registerHotkey({
    codes: ["Slash"],
    shift: true,
    byKey: true,
    label: "?",
    description: () => t("ui.hotkeys.help"),
    handler: showShortcuts,
  });
  AREAS.forEach((area, index) => {
    registerHotkey({
      codes: [`Digit${index + 1}`, `Numpad${index + 1}`],
      label: String(index + 1),
      description: () => t("ui.hotkeys.goto", { area: t(`area.${area}`) }),
      handler: () => goTo(area),
    });
  });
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
  registerShortcuts();
  initHotkeys();
  document.getElementById("theme-toggle").addEventListener("click", cycleTheme);
  document.getElementById("lang-toggle").addEventListener("click", () => {
    chooseLanguage(LANGUAGES[(LANGUAGES.indexOf(currentLanguage()) + 1) % LANGUAGES.length]);
  });
  document.addEventListener("cl:theme", syncControls);
  document.addEventListener("cl:language", () => {
    syncControls();
    renderCurrentProject();
    if (areaFromHash() === "projects" || document.getElementById("project-note")) {
      renderRoute(false);  // these views are drawn by scripts from the data, so they are drawn again
    } else {
      updateTitle();
    }
  });
  window.addEventListener("hashchange", () => renderRoute(true));
  const restoring = restoreCurrentProject();
  if (areaFromHash() === "data") {
    await restoring;  // the Data page needs to know the current project when it is drawn
  }
  renderRoute(false);
  restoring.then(() => {
    const note = document.getElementById("project-note");
    if (note) {
      renderProjectNote(note);
    }
  });
}

boot();
