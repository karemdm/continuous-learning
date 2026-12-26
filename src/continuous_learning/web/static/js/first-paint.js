/*
 * Applies the saved choices before the first paint, so the page is never drawn in a state it is about to leave:
 * - the theme: a dark choice does not flash white;
 * - the sidebar: collapsed when the person chose it or the window is under 1280 px (shell/sidebar.js takes over);
 * - the language: when the scripts will switch the page to another language than the one the server wrote it in
 *   (a choice saved before the cookie existed, or the language of the browser), the page stays hidden until
 *   shell/i18n.js has translated it (shell.css shows it anyway after a moment if the scripts never run).
 * A classic script on purpose: it must run before the page is drawn, and the page allows no inline script. The keys
 * must match shell/store.js ("cl." prefix), shell/theme.js ("theme"), shell/sidebar.js ("sidebar") and
 * shell/i18n.js ("lang", chosen in the same order as its pickInitialLanguage).
 */
{
  const root = document.documentElement;
  const languages = ["pt", "en"];
  const read = (key) => {
    try {
      return window.localStorage.getItem(`cl.${key}`);
    } catch (error) {
      return null;  /* storage can be blocked (private window, site data off): the defaults are used */
    }
  };
  const browserLanguage = (navigator.languages ?? [navigator.language])
    .map((tag) => String(tag).toLowerCase().split("-")[0])
    .find((primary) => languages.includes(primary));
  const saved = read("lang");
  const language = (languages.includes(saved) ? saved : browserLanguage) ?? root.dataset.defaultLang;

  const theme = read("theme");
  if (theme === "light" || theme === "dark") {
    root.dataset.theme = theme;
  }
  if (read("sidebar") === "collapsed" || !window.matchMedia("(min-width: 1280px)").matches) {
    root.dataset.sidebar = "collapsed";
  }
  if (language !== root.dataset.defaultLang) {
    root.dataset.langPending = "";
  }
}
