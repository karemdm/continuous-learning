/**
 * The way to Models > Train for the types that learn there (boxes, polygons and masks), not from the learn button.
 * @module components/learn-train
 */

import { modelsHref } from "../shell/routes.js";
import { SHAPE_TYPES } from "../shell/types.js";

/**
 * Give the key of the label of the button that opens Train, in the words of the type.
 * @param {string} type - the annotation type.
 * @returns {string} the key (its `.help` is the tooltip).
 */
export function trainKey(type) {
  return SHAPE_TYPES.has(type) ? "ui.learn.to_train_shapes" : "ui.learn.to_train";
}

/**
 * Open Models on Train (the place where a type of objects learns).
 * @param {string} projectId - the project.
 */
export function openTrain(projectId) {
  window.location.hash = modelsHref(projectId, "train");
}
