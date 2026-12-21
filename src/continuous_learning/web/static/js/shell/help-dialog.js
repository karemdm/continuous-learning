/**
 * The help of the top bar ("?"): what the screen on display is for, what to do there, where the next step of the
 * project is, the loop of the app in five lines, the terms it uses and a link to the full guide, with a button to the
 * keyboard shortcuts. It is written for a
 * person who opens the app for the first time, so it names screens and buttons, never internals. It is written again
 * when the language changes while it is open.
 * @module shell/help-dialog
 */

import { openDialog } from "./dialog.js";
import { el } from "./dom.js";
import { t } from "./i18n.js";
import { parseHash, projectHref } from "./routes.js";
import { showShortcuts } from "./shortcuts-dialog.js";

/** The terms the help explains (`ui.help.terms.<term>`), each with the area where a person meets it. */
const TERMS = [
  ["levels", "label"],
  ["kept", "data"],
  ["version", "models"],
  ["task_job", "data"],
  ["tag_flag", "data"],
  ["cluster_region", "data"],
  ["leak", "data"],
  ["measure", "evaluate"],
  ["family", "models"],
  ["finetune", "models"],
  ["embedding", "data"],
  ["check", "label"],
];

/** The steps of the loop, in order, each with the area where it is done (`ui.help.loop.<step>`). */
const LOOP = [
  ["data", "data"],
  ["label", "label"],
  ["learn", "models"],
  ["review", "label"],
  ["evaluate", "evaluate"],
];

/**
 * Name the screen of a route for the help texts (`ui.help.screen.<screen>.what|do`).
 * @param {{kind: string, section: string|null}} route - the route (see `parseHash`).
 * @returns {string} "projects", "activity", "app_settings" or the section of the project ("overview", "data", "label",
 *   "models", "evaluate" or "settings").
 */
export function helpScreen(route) {
  if (route.kind === "settings") {
    return "app_settings";
  }
  if (route.kind === "activity") {
    return "activity";
  }
  return route.kind === "project" ? route.section : "projects";
}

/** The screens whose name is not an `area.<screen>` text. */
const SCREEN_TITLES = {
  app_settings: () => t("ui.nav.app_settings"),
  activity: () => t("ui.activity.label"),
};

/** The help on display: its dialog, the route it speaks of and whether the shortcuts open when it closes. */
let shown = null;

/** The texts a screen of a project asks for in place of its own (`ui.help.screen.<variant>`), by project and screen. */
const variants = new Map();

/**
 * Make the help of a screen of a project speak of what that screen shows (the Label screen of an anomaly project
 * explains Normal and its overlays), or go back to the texts of the screen.
 * @param {string} projectId - the project.
 * @param {string} screen - the screen, for example "label".
 * @param {string|null} variant - the screen whose texts to use instead (`label_anomaly`), or null for its own.
 */
export function setScreenVariant(projectId, screen, variant) {
  variants.set(`${projectId}/${screen}`, variant);
}

/**
 * Give the screen whose texts the help writes for a route: the variant a screen asked for, else the screen.
 * @param {{kind: string, projectId: string|null}} route - the route on display.
 * @param {string} screen - the screen of the route (`helpScreen`).
 * @returns {string} the screen of the texts.
 */
function textScreen(route, screen) {
  return (route.kind === "project" && variants.get(`${route.projectId}/${screen}`)) || screen;
}

/**
 * Build the content of the help.
 * @param {{kind: string, projectId: string|null, section: string|null}} route - the route on display.
 * @returns {HTMLElement} the body.
 */
function buildBody(route) {
  const screen = helpScreen(route);
  const title = SCREEN_TITLES[screen]?.() ?? t(`area.${screen}`);
  const texts = textScreen(route, screen);
  // the link changes the address, and a new address closes the dialog
  const next =
    route.kind === "project" && route.section !== "overview"
      ? el("p", {}, t("ui.help.next"), " ", el("a", { href: projectHref(route.projectId, "overview"), text: t("ui.help.open_overview") }))
      : null;
  return el(
    "div",
    { class: "help-body" },
    el("h3", { class: "help-heading", text: t("ui.help.this_screen", { screen: title }) }),
    el("p", { text: t(`ui.help.screen.${texts}.what`) }),
    el("h3", { class: "help-heading", text: t("ui.help.what_to_do") }),
    el("p", { text: t(`ui.help.screen.${texts}.do`) }),
    next,
    el("h3", { class: "help-heading", text: t("ui.help.loop.title") }),
    el(
      "ol",
      { class: "help-loop" },
      ...LOOP.map(([step, area]) => el("li", {}, el("strong", { text: t(`area.${area}`) }), ": ", t(`ui.help.loop.${step}`))),
    ),
    el("p", { class: "muted", text: t("ui.help.loop.again") }),
    el("h3", { class: "help-heading", text: t("ui.help.terms.title") }),
    el("ul", { class: "help-terms" }, ...TERMS.map(([term, area]) => termItem(term, area, route))),
    el("p", { class: "help-guide" }, el("a", { href: t("ui.help.guide_url"), target: "_blank", rel: "noopener noreferrer", text: t("ui.help.guide") })),
  );
}

/**
 * Write one term of the help, with a link to the area where it appears when a project is open.
 * @param {string} term - the term (`ui.help.terms.<term>`).
 * @param {string} area - the area of the project where the term appears.
 * @param {{kind: string, projectId: string|null}} route - the route on display.
 * @returns {HTMLElement} the item of the list.
 */
function termItem(term, area, route) {
  if (route.kind !== "project") {
    return el("li", { text: t(`ui.help.terms.${term}`) });
  }
  return el("li", {}, t(`ui.help.terms.${term}`), " ", el("a", { href: projectHref(route.projectId, area), text: t(`area.${area}`) }));
}

/**
 * Write the help again in the language just chosen.
 */
function redrawHelp() {
  if (!shown?.element.isConnected) {
    return;
  }
  const { element, route } = shown;
  element.querySelector(".dialog-title").textContent = t("ui.help.title");
  element.querySelector(".dialog-body").replaceChildren(buildBody(route));
  element.querySelector(".dialog-head .btn").setAttribute("aria-label", t("ui.close"));
  const [keys, closeText] = element.querySelectorAll(".dialog-foot .btn");
  keys.textContent = t("ui.hotkeys.title");
  closeText.textContent = t("ui.close");
}

/**
 * The help has closed: stop following the language and open the shortcuts when they were asked for (only now, so
 * their Close gives the focus back to the help button).
 */
function helpClosed() {
  document.removeEventListener("cl:language", redrawHelp);
  const wanted = shown?.shortcuts;
  shown = null;
  if (wanted) {
    showShortcuts();
  }
}

/**
 * Show the help of the screen on display.
 */
export function showHelp() {
  const route = parseHash(window.location.hash);
  const { element } = openDialog({
    title: t("ui.help.title"),
    body: buildBody(route),
    actions: [{ label: t("ui.hotkeys.title"), kind: "secondary", onClick: () => shown && (shown.shortcuts = true) }],
    onClose: helpClosed,
  });
  element.querySelector(".dialog-head .btn")?.focus({ preventScroll: true });  // the first line stays in view
  element.scrollTop = 0;
  element.querySelector(".dialog-body").scrollTop = 0;
  shown = { element, route, shortcuts: false };
  document.addEventListener("cl:language", redrawHelp);
}
