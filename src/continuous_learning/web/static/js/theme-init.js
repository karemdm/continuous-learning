/*
 * Applies the saved theme before the first paint so a dark choice does not flash white.
 * A classic script on purpose (it must run before the page is drawn); the rest is in shell/theme.js.
 * The storage key must match shell/store.js ("cl." prefix) and shell/theme.js ("theme").
 */
(function () {
  try {
    var choice = window.localStorage.getItem("cl.theme");
    if (choice === "light" || choice === "dark") {
      document.documentElement.dataset.theme = choice;
    }
  } catch (error) {
    /* storage can be blocked (private window, site data off): the system theme is used */
  }
})();
