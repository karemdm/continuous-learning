/**
 * The top bar (48 px): the breadcrumb, the annotation type switcher, the activity button, the command palette button, the help button (what the
 * screen is for and what to do there, see `help-dialog.js`) and the menu of the application (theme, language,
 * settings). Theme and language are not buttons of their own: they are two groups of the menu.
 * @module shell/topbar
 */

import { createPopover } from "../components/popover.js";
import { createTypeSwitcher, needsSwitcher } from "../components/type-switcher.js";
import { el } from "./dom.js";
import { currentLanguage, setLanguage, t } from "./i18n.js";
import { projectHref } from "./routes.js";
import { showHelp } from "./help-dialog.js";
import { showPalette } from "./palette.js";
import { THEMES, applyTheme, currentTheme } from "./theme.js";
import { icon } from "./icons.js";
import { showToast } from "./toast.js";
import { chosenType, loadTypes } from "./types.js";

/**
 * Name a tab of the application settings, as its button in the settings menu reads.
 * @param {string|null} tab - the tab of the settings route (see `parseHash`); null is General.
 * @returns {string} the name, empty for General (the page itself).
 */
export function settingsTabName(tab) {
  if (tab === null || tab === "general") {
    return "";
  }
  return t(tab === "trash" ? "ui.trash.title" : `ui.settings.section.${tab}`);
}

/**
 * Tell the crumbs of the breadcrumb.
 * @param {{kind: string, projectId: string|null, section: string|null, tab?: string|null}} route - the route (see `parseHash`).
 * @param {string} name - the name of the current project (empty outside a project).
 * @returns {Array<{text: string, href: string|null}>} the crumbs, the last one without an address.
 */
function crumbsFor(route, name) {
  const projects = { text: t("area.projects"), href: "#/projects" };
  if (route.kind === "settings") {
    const tab = settingsTabName(route.tab);
    const app = { text: t("ui.nav.app_settings"), href: tab === "" ? null : "#/settings" };
    return tab === "" ? [app] : [app, { text: tab, href: null }];
  }
  if (route.kind === "activity") {
    return [{ text: t("ui.activity.label"), href: null }];
  }
  if (route.kind === "project") {
    const project = { text: name, href: projectHref(route.projectId, "overview"), keep: true };
    // no name while the project of the address is read: its crumb waits rather than show another project
    return [projects, ...(name === "" ? [] : [project]), { text: t(`area.${route.section}`), href: null }];
  }
  if (route.kind === "not-found") {
    return [projects, { text: t("ui.notfound.title"), href: null }];
  }
  if (route.kind === "offline") {
    return [projects, { text: t("ui.offline.title"), href: null }];
  }
  return [{ text: t("area.projects"), href: null }];
}

/**
 * Draw the breadcrumb: "Projects / <project> / <section>"; every crumb but the last is a link.
 * @param {{kind: string, projectId: string|null, section: string|null}} route - the route.
 * @param {string} name - the name of the current project.
 */
export function drawBreadcrumb(route, name) {
  const crumbs = crumbsFor(route, name);
  const list = document.querySelector("#breadcrumb ol");
  list.replaceChildren(
    ...crumbs.map((crumb, index) => {
      const last = index === crumbs.length - 1;
      return el(
        "li",
        { class: crumb.keep || (last && crumbs.length < 3) ? "crumb crumb-keep" : "crumb" },
        crumb.href === null
          ? el("span", { class: "crumb-text", "aria-current": "page", text: crumb.text })
          : el("a", { class: "crumb-text", href: crumb.href, text: crumb.text }),
      );
    }),
  );
}

/**
 * Draw the annotation type switcher of the project (hidden with fewer than two types).
 * @param {string|null} projectId - the current project, or null outside a project.
 * @param {Function} onChange - called after the person chose another type, so the page is drawn again.
 * @returns {Promise<void>} resolves when the switcher is drawn.
 */
export async function drawTypeSwitcher(projectId, onChange) {
  const host = document.getElementById("topbar-type");
  host.dataset.project = projectId ?? "";
  if (projectId === null) {
    host.replaceChildren();
    return;
  }
  let types = [];
  try {
    types = await loadTypes(projectId);
  } catch (error) {
    /* no switcher: the pages show their own error */
  }
  if (host.dataset.project !== projectId) {
    return;  // the person went to another project while the types were read
  }
  if (!needsSwitcher(types)) {
    host.replaceChildren();
    return;
  }
  host.replaceChildren(createTypeSwitcher({ projectId, types, current: chosenType(projectId, types), onChange }));
}

/**
 * Mark the theme and the language now in use in the menu.
 */
export function syncMenu() {
  const theme = currentTheme();
  for (const item of document.querySelectorAll("[data-theme-choice]")) {
    item.setAttribute("aria-checked", String(item.dataset.themeChoice === theme));
  }
  const language = currentLanguage();
  for (const item of document.querySelectorAll("[data-lang-choice]")) {
    item.setAttribute("aria-checked", String(item.dataset.langChoice === language));
  }
  for (const item of document.querySelectorAll("[data-lang-pick]")) {
    item.setAttribute("aria-pressed", String(item.dataset.langPick === language));
  }
  paintThemeButton(theme);
}

/**
 * Show the theme now in use on the button of the top bar: its icon, and a tooltip that names it and the next one.
 * @param {string} theme - "system", "light" or "dark".
 */
function paintThemeButton(theme) {
  const button = document.getElementById("theme-button");
  const next = THEMES[(THEMES.indexOf(theme) + 1) % THEMES.length];
  const text = t("ui.theme.tooltip", { current: t(`ui.theme.${theme}`), next: t(`ui.theme.${next}`) });
  button.replaceChildren(icon(`theme_${theme}`));
  button.setAttribute("aria-label", text);
  button.setAttribute("title", text);
}

/**
 * Switch to the next theme of the cycle (System, Light, Dark).
 */
function cycleTheme() {
  const theme = currentTheme();
  applyTheme(THEMES[(THEMES.indexOf(theme) + 1) % THEMES.length]);
}

/**
 * Change the language from a button of the top bar.
 * @param {HTMLElement} item - the button; its `data-lang-pick` is the language.
 */
async function toggleLanguage(item) {
  try {
    await setLanguage(item.dataset.langPick);
  } catch (error) {
    showToast(t("ui.error.network"), { kind: "error" });
  }
}

/**
 * Connect the help button, the palette, the theme and language controls and the menu that holds them on a phone.
 */
export function initTopbar() {
  const menu = createPopover({
    wrapper: document.getElementById("app-menu"),
    button: document.getElementById("app-menu-button"),
    panel: document.getElementById("app-menu-panel"),
    onOpen: syncMenu,
  });
  for (const item of document.querySelectorAll("#app-menu [data-theme-choice]")) {
    item.addEventListener("click", () => {
      applyTheme(THEMES.includes(item.dataset.themeChoice) ? item.dataset.themeChoice : "system");
      menu.close(true);
    });
  }
  for (const item of document.querySelectorAll("#app-menu [data-lang-choice]")) {
    item.addEventListener("click", async () => {
      menu.close(true);
      try {
        await setLanguage(item.dataset.langChoice);
      } catch (error) {
        showToast(t("ui.error.network"), { kind: "error" });
      }
    });
  }
  document.getElementById("theme-button").addEventListener("click", cycleTheme);
  for (const item of document.querySelectorAll("[data-lang-pick]")) {
    item.addEventListener("click", () => toggleLanguage(item));
  }
  document.getElementById("help-button").addEventListener("click", showHelp);
  document.getElementById("palette-button").addEventListener("click", () => showPalette());
  syncMenu();
}
