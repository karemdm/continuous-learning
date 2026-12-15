/**
 * The line of the Overview that points to Curation: how many groups of near-copies cross images taught and images
 * kept to measure (a leak the measure should not have), with a link that opens Curation on that check. It stays
 * hidden while there is no leak, or the images are not embedded yet.
 * @module components/curation/curation-link
 */

import { ApiError, api } from "../../shell/api.js";
import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";
import { projectHref } from "../../shell/routes.js";
import { writeSetting } from "../../shell/store.js";
import { tabKey } from "../data/data-state.js";


/**
 * Read the leaks of a project.
 * @param {string} projectId - the project.
 * @returns {Promise<number>} how many groups cross taught and kept-to-measure images (0 when it cannot be read).
 */
async function readLeaks(projectId) {
  try {
    const findings = await api(`/api/projects/${projectId}/curation/findings`, { quiet: true });
    return findings.ready ? findings.counts.leaks : 0;
  } catch (error) {
    if (error instanceof ApiError) {
      return 0;
    }
    throw error;
  }
}

/**
 * Draw the line in its host, or hide the host.
 * @param {HTMLElement} host - the element of the Overview.
 * @param {{id: string}} project - the project.
 * @returns {Promise<void>} resolves when drawn.
 */
export async function mountCurationLink(host, project) {
  const leaks = await readLeaks(project.id);
  host.hidden = leaks === 0;
  if (leaks === 0) {
    host.replaceChildren();
    return;
  }
  const link = el("a", { href: projectHref(project.id, "data"), text: t("ui.curation.overview_open") });
  link.addEventListener("click", () => writeSetting(tabKey(project.id), "curation"));
  host.replaceChildren(el("span", { text: `${t("ui.curation.overview_leaks", { count: leaks })} ` }), link);
}
