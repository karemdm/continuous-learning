/**
 * The navigation of the shell: the sidebar (Projects, the sections of the open project, the application settings),
 * the bottom bar of a phone, the project switcher and how they collapse.
 *
 * The sidebar is 232 px wide and collapses to 56 px of icons (the choice is remembered in the browser). It is
 * collapsed by itself below 1280 px, where the toggle opens it over the page for a moment
 * (a "peek") instead of pushing the page. Below 768 px it is a drawer that the menu button of the top bar opens, and
 * the bottom bar takes over: Overview, Data, Label, Models and More.
 * @module shell/sidebar
 */

import { createPopover } from "../components/popover.js";
import { api } from "./api.js";
import { el } from "./dom.js";
import { t } from "./i18n.js";
import { projectHref } from "./routes.js";
import { readSetting, writeSetting } from "./store.js";

const STORAGE_KEY = "sidebar";
const WIDE = "(min-width: 1280px)";
const PHONE = "(max-width: 767px)";

const shell = document.getElementById("shell");
const sidebar = document.getElementById("sidebar");
const scrim = document.getElementById("scrim");
const toggle = document.getElementById("sidebar-toggle");

let state = { kind: "projects", projectId: null, section: null, name: "" };
let peek = false;
let drawer = false;
let projectMenu = null;
let layout = "";

/**
 * Tell whether a media query matches now.
 * @param {string} query - the media query.
 * @returns {boolean} true when it matches.
 */
function matches(query) {
  return window.matchMedia(query).matches;
}

/**
 * Tell whether the sidebar collapses by itself (a narrow window; the same on every section).
 * @returns {boolean} true when it is collapsed whatever the person chose.
 */
function autoCollapsed() {
  return !matches(WIDE);
}

/**
 * Name the layout of the navigation (wide, medium or phone), to see when a resize changed it.
 * @returns {string} the name.
 */
function layoutKey() {
  return `${matches(WIDE)}-${matches(PHONE)}`;
}

/**
 * Give the key of the navigation item that stands for the page on screen.
 * @param {{kind: string, section: string|null}} route - the route (see `parseHash`).
 * @returns {string|null} "projects", "activity", "app-settings", a section name or null.
 */
function navKey(route) {
  if (route.kind === "project") {
    return route.section;
  }
  return { projects: "projects", activity: "activity", settings: "app-settings" }[route.kind] ?? null;
}

/**
 * Show or hide the scrim and the inert state that belong to the drawer and the peek.
 */
function syncOverlay() {
  scrim.hidden = !(drawer || peek);
  const phone = matches(PHONE);
  sidebar.inert = phone && !drawer;
  // an open drawer is modal: the page and the bottom bar cannot take the focus while it is on screen
  const behind = phone && drawer;
  for (const part of [document.querySelector(".content"), document.getElementById("bottombar")]) {
    part.inert = behind;
  }
  document.getElementById("open-drawer").setAttribute("aria-expanded", String(behind));
}

/**
 * Draw the collapsed or expanded sidebar from the saved choice, the window and the section.
 */
function syncSidebar() {
  const collapsed = readSetting(STORAGE_KEY, "expanded") === "collapsed" || autoCollapsed();
  if (!collapsed) {
    peek = false;
  }
  shell.dataset.collapsed = String(collapsed);
  shell.dataset.peek = String(peek);
  shell.dataset.drawer = drawer ? "open" : "closed";
  const open = !collapsed || peek;
  toggle.setAttribute("aria-expanded", String(open));
  toggle.querySelector("[data-i18n]").dataset.i18n = open ? "ui.nav.collapse" : "ui.nav.expand";
  toggle.querySelector("[data-i18n]").textContent = t(open ? "ui.nav.collapse" : "ui.nav.expand");
  // the visible text is the project name: the accessible name starts with it (WCAG 2.5.3 Label in Name)
  document.getElementById("project-switcher").setAttribute(
    "aria-label",
    state.name ? t("ui.nav.switch_project_named", { name: state.name }) : t("ui.nav.switch_project"),
  );
  const brand = sidebar.querySelector(".brand");
  brand.setAttribute("aria-label", t("ui.app_name"));
  for (const item of sidebar.querySelectorAll(".nav-item, .project-switcher")) {
    const text = item.querySelector(".nav-text:not(.project-chevron)");
    const label = item.classList.contains("project-switcher") ? state.name : text?.textContent;
    if (collapsed && !peek && label) {
      item.setAttribute("title", label);
      if (item.classList.contains("nav-item")) {
        item.setAttribute("aria-label", label);  // the text is hidden in the rail: keep the name for a screen reader
      }
    } else {
      item.removeAttribute("title");
      if (item.classList.contains("nav-item")) {
        item.removeAttribute("aria-label");
      }
    }
  }
  syncOverlay();
}

/**
 * Close the drawer and the peek (after a navigation, Esc or a click on the scrim).
 */
function closeOverlays() {
  const was = drawer || peek;
  drawer = false;
  peek = false;
  syncSidebar();
  return was;
}

/**
 * Change the width of the sidebar: the saved choice on a wide window, a peek where it collapses by itself.
 */
function toggleSidebar() {
  if (autoCollapsed()) {
    peek = !peek;
  } else {
    writeSetting(STORAGE_KEY, readSetting(STORAGE_KEY, "expanded") === "collapsed" ? "expanded" : "collapsed");
  }
  syncSidebar();
}

/**
 * Fill the list of the project switcher.
 * @param {Array<{id: string, name: string}>} projects - the projects, newest first.
 * @param {string} filter - the text typed in the search box.
 */
function drawProjectList(projects, filter) {
  const list = document.getElementById("project-menu-list");
  const needle = filter.trim().toLowerCase();
  const shown = projects.filter((project) => project.name.toLowerCase().includes(needle));
  const section = state.section ?? "overview";
  list.replaceChildren(
    ...shown.map((project) =>
      el(
        "li",
        {},
        el(
          "a",
          {
            class: "menu-item popover-item",
            href: projectHref(project.id, section),
            "aria-current": project.id === state.projectId ? "true" : null,
          },
          el("span", { class: "project-dot", "aria-hidden": "true", text: [...project.name][0].toUpperCase() }),
          el("span", { class: "menu-text", text: project.name }),
        ),
      ),
    ),
  );
  if (shown.length === 0) {
    list.replaceChildren(el("li", { class: "menu-empty muted", text: t("ui.nav.no_match") }));
  }
}

/**
 * Open the project switcher: clear the search, draw the list known and read it again.
 * @param {{projects: Array<{id: string, name: string}>, search: HTMLInputElement}} s - the projects listed and the
 *   search box.
 */
function openProjectMenu(s) {
  s.search.value = "";
  drawProjectList(s.projects, "");
  api("/api/projects", { quiet: true }).then(
    (listing) => {
      s.projects = [...listing.projects].reverse();
      drawProjectList(s.projects, s.search.value);
    },
    () => {},
  );
}

/**
 * Connect the project switcher: it lists the projects (newest first) each time it opens, with a search box.
 */
function initProjectSwitcher() {
  const s = { projects: [], search: document.getElementById("project-search") };
  projectMenu = createPopover({
    wrapper: document.getElementById("project-switch"),
    button: document.getElementById("project-switcher"),
    panel: document.getElementById("project-menu"),
    onOpen: () => openProjectMenu(s),
  });
  s.search.addEventListener("input", () => drawProjectList(s.projects, s.search.value));
  document.getElementById("project-menu").addEventListener("click", (event) => {
    if (event.target.closest("a")) {
      projectMenu.close(false);
    }
  });
}

/**
 * Connect the "More" sheet of the bottom bar.
 */
function initMore() {
  const more = createPopover({
    wrapper: document.getElementById("bottom-more"),
    button: document.getElementById("more-button"),
    panel: document.getElementById("more-panel"),
  });
  document.getElementById("more-panel").addEventListener("click", (event) => {
    if (event.target.closest("a")) {
      more.close(false);
    }
  });
}

/**
 * Start the sidebar over after a resize or a rotation, so no drawer or peek is left half open.
 */
function restartSidebar() {
  drawer = false;
  peek = false;
  layout = layoutKey();
  syncSidebar();
}

/**
 * Start the navigation: the collapse button, the drawer of a phone and the sheets.
 */
export function initSidebar() {
  toggle.addEventListener("click", toggleSidebar);
  document.getElementById("open-drawer").addEventListener("click", () => {
    drawer = true;
    syncSidebar();
    sidebar.querySelector("a, button")?.focus();
  });
  scrim.addEventListener("click", () => {
    if (closeOverlays()) {
      document.getElementById("open-drawer").focus();  // the focus was in the drawer that is gone
    }
  });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && (drawer || peek) && closeOverlays()) {
      document.getElementById("open-drawer").focus();
    }
  });
  layout = layoutKey();
  for (const query of [WIDE, PHONE]) {
    window.matchMedia(query).addEventListener("change", restartSidebar);
  }
  // some windows resize without a media event: the layout is checked again on every resize
  window.addEventListener("resize", () => {
    if (layoutKey() !== layout) {
      restartSidebar();
    }
  });
  initProjectSwitcher();
  initMore();
  syncSidebar();
}

/**
 * Draw the navigation for the page on screen: the addresses of the project items, the current one, the project
 * name, and what shows outside a project.
 * @param {{kind: string, projectId: string|null, section: string|null, name: string}} next - the route and the name
 *   of the current project (empty outside a project).
 */
export function updateSidebar(next) {
  state = { ...next };
  const inside = next.kind === "project";
  const key = navKey(next);
  for (const link of document.querySelectorAll("[data-section]")) {
    if (inside) {
      link.setAttribute("href", projectHref(next.projectId, link.dataset.section));
    }
  }
  for (const link of document.querySelectorAll("[data-nav]")) {
    if (link.dataset.nav === key) {
      link.setAttribute("aria-current", "page");
    } else {
      link.removeAttribute("aria-current");
    }
  }
  document.getElementById("nav-project").hidden = !inside;
  for (const item of document.querySelectorAll("#bottombar [data-inside]")) {
    item.hidden = !inside;
  }
  for (const item of document.querySelectorAll("#bottombar [data-outside]")) {
    item.hidden = inside;
  }
  document.getElementById("switcher-name").textContent = next.name;
  document.getElementById("project-dot").textContent = next.name ? [...next.name][0].toUpperCase() : "";
  drawer = false;
  peek = false;
  projectMenu?.close(false);
  syncSidebar();
}
