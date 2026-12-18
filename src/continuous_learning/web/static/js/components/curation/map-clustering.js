/**
 * The Clustering part of the Map options menu: the method of the clusters (k-means with k chosen by the app, k-means
 * with a chosen k, HDBSCAN, agglomerative Ward), the number of clusters where it counts, one line on what the method
 * does and Apply, which keeps the choice for the project and makes the map again. HDBSCAN and Ward need
 * scikit-learn, which the UMAP layout installs; without it they are offered disabled and a line says so.
 * @module components/curation/map-clustering
 */

import { el } from "../../shell/dom.js";
import { t } from "../../shell/i18n.js";

/** The methods, in the order of the list. */
export const METHODS = ["auto", "kmeans", "hdbscan", "ward"];
const WITH_K = new Set(["kmeans", "ward"]);
const NEEDS_SKLEARN = new Set(["hdbscan", "ward"]);
const K_LOW = 2;
const K_HIGH = 50;
const DEFAULT_K = 8;

/**
 * Give the choice to send: the method and, for k-means with a chosen k and Ward, the number of clusters in range.
 * @param {string} method - the method.
 * @param {string|number} k - the number typed.
 * @returns {{method: string, k: number|null}} the choice.
 */
export function clusteringChoice(method, k) {
  if (!WITH_K.has(method)) {
    return { method, k: null };
  }
  const number = Math.round(Number(k));
  return { method, k: Number.isFinite(number) && number > 0 ? Math.max(K_LOW, Math.min(K_HIGH, number)) : DEFAULT_K };
}

/**
 * Tell whether a method can run now.
 * @param {string} method - the method.
 * @param {boolean} sklearn - whether scikit-learn is installed.
 * @returns {boolean} true when it can be chosen.
 */
export function methodAvailable(method, sklearn) {
  return sklearn || !NEEDS_SKLEARN.has(method);
}

/**
 * Give the name of a method and its one line of help.
 * @param {string} method - `auto`, `kmeans`, `hdbscan` or `ward`.
 * @returns {{name: string, help: string}} the translated texts.
 */
function methodTexts(method) {
  const texts = {
    auto: { name: t("ui.curation.map.cluster_method.auto"), help: t("ui.curation.map.cluster_help.auto") },
    kmeans: { name: t("ui.curation.map.cluster_method.kmeans"), help: t("ui.curation.map.cluster_help.kmeans") },
    hdbscan: { name: t("ui.curation.map.cluster_method.hdbscan"), help: t("ui.curation.map.cluster_help.hdbscan") },
    ward: { name: t("ui.curation.map.cluster_method.ward"), help: t("ui.curation.map.cluster_help.ward") },
  };
  return texts[method];
}

/**
 * Show the number of clusters only for the methods that take it, and the help of the method picked.
 * @param {HTMLSelectElement} select - the method.
 * @param {HTMLElement} countLabel - the number of clusters with its label.
 * @param {HTMLElement} help - the line of help.
 */
function syncClustering(select, countLabel, help) {
  countLabel.hidden = !WITH_K.has(select.value);
  help.textContent = methodTexts(select.value).help;
}

/**
 * Give the name of a method in the select: a method that needs Install UMAP layout says so while it is off.
 * @param {string} method - the method.
 * @param {boolean} sklearn - whether scikit-learn is installed.
 * @returns {string} the translated name.
 */
export function methodOption(method, sklearn) {
  const name = methodTexts(method).name;
  return methodAvailable(method, sklearn) ? name : t("ui.curation.map.cluster_method_locked", { name });
}

/**
 * Build the Clustering part of the Map options panel.
 * @param {Object|undefined} clustering - the `clustering` of the map answer: `method`, `k`, `chosen` and `sklearn`.
 * @param {Function} apply - called with the choice when Apply is pressed.
 * @returns {HTMLElement} the part.
 */
export function clusteringPart(clustering, apply) {
  const info = clustering ?? { method: "auto", k: null, chosen: { method: "auto", k: null }, sklearn: false };
  const chosen = info.chosen ?? info;
  const options = METHODS.map((method) => {
    const disabled = !methodAvailable(method, info.sklearn);
    return el("option", { value: method, text: methodOption(method, info.sklearn), disabled });
  });
  const label = t("ui.curation.map.clustering");
  const select = el("select", { class: "input cur-cluster-method", "aria-label": label }, ...options);
  select.value = methodAvailable(chosen.method, info.sklearn) ? chosen.method : "auto";
  const count = el("input", { type: "number", class: "input cur-cluster-k", min: String(K_LOW), max: String(K_HIGH), value: String(chosen.k ?? DEFAULT_K) });
  const countLabel = el("label", { class: "cur-cluster-count" }, el("span", { text: t("ui.curation.map.cluster_count") }), count);
  const help = el("p", { class: "muted cur-options-help" });
  const button = el("button", { type: "button", class: "btn btn-secondary btn-sm", text: t("ui.curation.map.cluster_apply"), onclick: () => apply(clusteringChoice(select.value, count.value)) });
  select.addEventListener("change", () => syncClustering(select, countLabel, help));
  syncClustering(select, countLabel, help);
  const fallback = info.method !== chosen.method ? el("p", { class: "muted cur-options-help", text: t("ui.curation.map.cluster_fallback") }) : null;
  const extra = info.sklearn ? null : el("p", { class: "muted cur-options-help", text: t("ui.curation.map.cluster_extra") });
  return el("div", { class: "cur-clustering", role: "group", "aria-label": t("ui.curation.map.clustering") }, el("p", { class: "cur-options-line", text: t("ui.curation.map.clustering") }), select, countLabel, help, extra, fallback, button);
}
