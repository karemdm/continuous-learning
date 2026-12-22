/**
 * The state of click-to-segment: one object that every function of the tool receives (`s`).
 * @module components/shapes/sam-state
 */

import { readSetting } from "../../shell/store.js";
import { DEFAULT_ENGINE, ENGINE_KEY } from "./sam-config.js";

/**
 * Make the state of click-to-segment: the tool, the image, the prompts, the candidates and the job that encodes the image.
 * @param {Object} host - what `createMaskSam` received.
 * @returns {Object} the state, shared by every function of the tool (the elements are added by `buildSamDom`).
 */
export function createState(host) {
  return {
    host,
    surface: host.surface,
    layer: host.layer,
    service: host.service,
    tool: "select",
    imageId: null,
    nextId: null,
    /** `idle`, `preparing`, `ready` or `failed`, for the image on screen. */
    status: "idle",
    job: null,
    seconds: null,
    /** True while the weights the person agreed to download come in, before the image is computed. */
    downloading: false,
    points: [],
    /** True from a click until the pointer leaves the point it placed: that point shows no "click to remove" hint. */
    fresh: false,
    box: null,
    candidates: [],
    chosen: 0,
    best: null,
    negative: false,
    /** The networks the server offers (`{component, label, licence, research_only}`) and the one in use. */
    engines: [],
    engine: readSetting(ENGINE_KEY, DEFAULT_ENGINE),
    /** True while the outline of the candidate being kept as a polygon is asked from the server. */
    tracing: false,
    gesture: null,
    /** Counts the decodes: an answer older than the last request is dropped. */
    asked: 0,
    slow: false,
    decoded: false,
    pollTimer: 0,
    failure: null,
    /** What the screen was last told about the next image, so it hears only a change. */
    nextShown: false,
    ready: new Set(),
  };
}
