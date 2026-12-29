/**
 * The **Issues** filter of the Label screen of boxes, polygons and masks: a chip beside "Check labels" with the number
 * of images whose objects the geometry checks flag ("Issues (4)", the ignored objects left out). Pressed, the queue
 * lists only those images (`geometry_issues=true`, with the classes of the filter) and the review segments let go;
 * pressed again, it goes back to the list it left (with the classes chosen since) and to the image that was open
 * there. An image stays in the list while it is fixed, so the person sees the strip go; the count is read
 * again a moment after each save or ignore.
 * @module components/geometry-filter
 */

import { ApiError, api } from "../shell/api.js";
import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { ISSUES, withClassIds } from "../shell/image-filter.js";
import { reviewSegment } from "./review/review-scope.js";
import { scopeQuery } from "./scope-bar.js";

/** How long after a save the count is read again (quick changes read it once). */
const COUNT_DELAY_MS = 800;

/** The list the chip goes back to when it does not know the one it left. */
const LABELED = { kind: "labeled", classIds: [] };

/**
 * Tell whether the queue lists the images with geometry issues.
 * @param {Object} s - the state of the screen (`filter`).
 * @returns {boolean} true while the Issues filter is on.
 */
export function isIssues(s) {
  return s.filter?.kind === ISSUES;
}

/**
 * Build the chip beside "Check labels" (the end of the upper row of the review filter).
 * @param {Object} s - the state of the screen (`reviewFilter`, `queue`, `filters` and `check` are built).
 */
export function buildIssuesFilter(s) {
  const f = { count: undefined, timer: null, text: el("span") };  // undefined until read, null when it could not be
  f.button = el("button", { type: "button", class: "btn btn-secondary btn-sm label-issues-open", "aria-pressed": "false", onclick: () => toggleIssues(s) }, icon("warning"), f.text);
  s.issuesFilter = f;
  s.reviewFilter.element.querySelector(".review-row-upper")?.append(f.button);
  paintIssuesFilter(s);
  readIssueCount(s);
}

/**
 * Write the chip: its name with the count, its help and whether it is pressed. It stays hidden until the first
 * count is read (so it does not show and then go on a screen with no problem), and with no problem.
 * @param {Object} s - the state of the screen.
 */
export function paintIssuesFilter(s) {
  const f = s.issuesFilter;
  if (!f) {
    return;
  }
  const name = t("ui.checks.filter");
  f.text.textContent = f.count === undefined || f.count === null ? name : t("ui.flags.filter_count", { name, number: formatNumber(f.count) });
  f.button.title = t("ui.checks.filter_help");
  f.button.setAttribute("aria-pressed", String(isIssues(s)));
  f.button.hidden = (f.count === undefined || f.count === 0) && !isIssues(s);  // nothing to fix: it comes back with the first problem
}

/**
 * Read how many images of the task or job on screen have a geometry issue not ignored, now.
 * @param {Object} s - the state of the screen.
 * @returns {Promise<void>} resolves when the count is drawn (a failed first read shows the chip without it, a
 *   failed later read keeps the count drawn before).
 */
async function readIssueCount(s) {
  try {
    const query = new URLSearchParams({ ...(s.scope ? scopeQuery(s.scope) : {}), limit: "0" }).toString();
    s.issuesFilter.count = (await api(`${s.base}/geometry-issues?${query}`, { quiet: true })).image_count;
  } catch (error) {
    if (!(error instanceof ApiError)) {
      throw error;
    }
    s.issuesFilter.count ??= null;
  }
  if (!s.signal.aborted) {
    paintIssuesFilter(s);
  }
}

/**
 * Read the count again a moment after a change (a save, an ignore).
 * @param {Object} s - the state of the screen.
 */
export function countLater(s) {
  const f = s.issuesFilter;
  if (!f) {
    return;
  }
  window.clearTimeout(f.timer);
  f.timer = window.setTimeout(() => readIssueCount(s), COUNT_DELAY_MS);
}

/**
 * Press or release the chip.
 * @param {Object} s - the state of the screen.
 */
function toggleIssues(s) {
  if (isIssues(s)) {
    leaveIssues(s);
    return;
  }
  s.issuesFilter.before = { filter: s.filter ?? LABELED, index: s.queue.index(), image: s.queue.current() };
  s.filter = { kind: ISSUES, classIds: s.filter?.classIds ?? [] };
  s.classIds = s.filter.classIds;
  s.reviewFilter.set({ segment: null, level: null });
  s.filters.set(s.filter);
  paintIssuesFilter(s);
  s.queue.reload(s.filter);
  s.check.screen.refreshSummary(s);
}

/**
 * Release the chip: show the list it left again (with the classes chosen since) and the image that was open
 * there, or the one at its old place when that list no longer has it.
 * @param {Object} s - the state of the screen.
 */
function leaveIssues(s) {
  // opened from the address, the list it left is not known: Labeled, on the image on screen
  const before = s.issuesFilter.before ?? { filter: LABELED, index: 0, image: s.queue.current() };
  const image = before.image ?? null;
  s.issuesFilter.before = null;
  s.filter = withClassIds(before.filter, s.filter.classIds ?? []);
  s.classIds = s.filter.classIds ?? [];
  const segment = reviewSegment(s.filter);
  const status = s.filter.status?.[0] ?? null;
  const level = s.filter.level ?? null;
  s.reviewFilter.set({ segment, level, status, includeReference: s.includeHeld, order: s.order });
  s.filters.set(s.filter);
  paintIssuesFilter(s);
  s.queue.reload(s.filter, image ? { id: image.id, index: Math.max(0, before.index) } : null);
  s.check.screen.refreshSummary(s);
}
