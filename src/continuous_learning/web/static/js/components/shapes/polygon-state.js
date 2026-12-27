/**
 * The state of a polygon editor: one object that every function of the editor receives (`s`).
 * @module components/shapes/polygon-state
 */

let editors = 0;  // a number per editor, so the ids of its SVG patterns never meet another one's

/** Do nothing (the default of the callbacks the screen may leave out). */
function noop() {}

/**
 * Make the state of an editor: the shapes, the selection, the tool, the gesture and the polygon being drawn, plus the
 * options the screen gave. The drawing code gets the elements added by the builders of `polygon-dom.js`.
 * @param {Object} options - what `createPolygonEditor` received.
 * @returns {Object} the state, shared by every function of the editor.
 */
export function createState(options) {
  editors += 1;
  return {
    host: options.host,
    onCommit: options.onCommit,
    onSelect: options.onSelect,
    onHover: options.onHover,
    currentClass: options.currentClass,
    classOf: options.classOf,
    digitOf: options.digitOf,
    maskUrl: options.maskUrl,
    announce: options.announce ?? noop,
    segment: options.segment ?? null,
    hasRegion: options.hasRegion ?? (() => false),
    hasGuesses: options.hasGuesses ?? (() => false),
    useRegion: options.useRegion ?? noop,
    onNextReady: options.onNextReady ?? noop,
    onMaskRead: options.onMaskRead ?? noop,
    uid: editors,
    shapes: [],
    hiddenIds: new Set(),
    isolatedClass: null,
    size: { width: 1, height: 1 },
    selectedId: null,
    /** The ids of every selected shape: `selectedId` and the ones added with Shift or Ctrl. */
    group: new Set(),
    hoverId: null,
    tool: "select",
    mode: "add",
    snapEdges: false,
    gesture: null,
    /** The polygon being drawn: `{points, cursor}` (relative vertices and the pointer), or null. */
    draft: null,
    /** The vertices picked on the selected polygon (`vertexKey`). */
    picked: new Set(),
    edgeHover: null,
    snapped: null,
    lastTap: null,
    message: null,
    messageTimer: 0,
    taken: new Set(),
    fillShare: 0.2,
    fingers: new Set(),
  };
}
