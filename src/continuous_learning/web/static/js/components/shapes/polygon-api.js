/**
 * The methods of the polygon editor that the box screen calls (the interface of the box editor, plus the ones of
 * polygons and masks), in groups that `createPolygonEditor` joins.
 * @module components/shapes/polygon-api
 */

import { nextBoxId } from "../boxes/box-editor.js";
import { maskChanged } from "./mask-pixels.js";
import { DUPLICATE_SHIFT, NEW_SHARE } from "./polygon-config.js";
import { changeRings, close, commit, copy, refresh, removeLastPoint, select, setMode } from "./polygon-edit.js";
import {
  edgeMiddle,
  MIN_POINTS,
  moveRings,
  moveVertices,
  ringsOf,
  withRings,
  withVertex,
} from "./polygon-geometry.js";
import { readVertexKey, vertexKey } from "./polygon-helpers.js";
import { describe, say, selectedPolygon, sizeText } from "./polygon-query.js";
import {
  drawChips,
  drawDraft,
  drawHandles,
  drawMasks,
  drawShapes,
  paintHud,
  render,
  showSnap,
} from "./polygon-view.js";

/**
 * The methods of the editor that give and take the shapes: the image, the list, the selection, the hover, the visibility, the descriptions and the redraw.
 * @param {Object} s - the state of the editor.
 * @returns {Object} the methods.
 */
export function shapesApi(s) {
  return {
    /**
     * Give the editor the size of the image (in pixels of the original).
     * @param {number} width - the width.
     * @param {number} height - the height.
     */
    setImage(width, height) {
      s.size = { width: Math.max(1, width), height: Math.max(1, height) };
      s.brush.cancel();
      s.layer.setImage(s.size.width, s.size.height);
    },
    /**
     * Show the shapes of an image (after loading it, an undo or a redo); the selection stays when its shape does.
     * @param {Object[]} next - the polygons and masks.
     * @param {Iterable<string>} [seen] - ids used before on this image (new ids never take them again).
     */
    setBoxes(next, seen = []) {
      s.shapes = next.map((shape) => copy(s, shape));
      s.taken = new Set([...seen, ...s.shapes.map((shape) => shape.id)]);
      if (!s.shapes.some((shape) => shape.id === s.selectedId)) {
        s.selectedId = null;
        s.picked = new Set();
      }
      const polygon = selectedPolygon(s);
      const sizes = polygon ? ringsOf(polygon).map((ring) => ring.length) : [];
      s.picked = new Set([...s.picked].filter((key) => { const [ring, index] = readVertexKey(key); return index < (sizes[ring] ?? 0); }));
      s.gesture = null;
      s.draft = null;
      s.edgeHover = null;
      showSnap(s, null);
      s.brush.cancel();
      for (const shape of s.shapes) {
        if (shape.kind === "mask" && !shape.bits) {
          s.layer.load(shape, s.maskUrl(shape.id), () => drawMasks(s));  // the stored pixels, read once
        }
      }
      render(s);
    },
    boxes: () => s.shapes.map((shape) => copy(s, shape)),
    select: (id) => select(s, id),
    selected: () => s.shapes.find((shape) => shape.id === s.selectedId) ?? null,
    /**
     * Highlight a shape (the Shapes list hovers it) and dim the others.
     * @param {string|null} id - the shape id, or null.
     */
    setHover(id) {
      s.hoverId = id;
      drawShapes(s);
      drawChips(s);
    },
    /**
     * Hide shapes (the eye of the Shapes list: not drawn, not hit-tested) and dim the shapes of the other classes.
     * @param {Set<string>} ids - the ids of the shapes to hide.
     * @param {string|null} classId - the class shown alone (the others are dimmed), or null.
     */
    setVisibility(ids, classId) {
      s.hiddenIds = ids;
      s.isolatedClass = classId;
      render(s);
    },
    describe: (shape) => describe(s, shape),
    sizeText: (shape) => sizeText(s, shape),
    render: () => render(s),
    refresh: () => refresh(s)
  };
}

/**
 * The methods of the editor that change the list: copies, deletions, the class and walking through the shapes.
 * @param {Object} s - the state of the editor.
 * @returns {Object} the methods.
 */
export function editApi(s) {
  return {
    /**
     * Add a copy of a polygon, a little to the right and down, and select it (a mask is not copied here).
     * @param {string} id - the id of the shape to copy.
     * @returns {boolean} true when the shape was copied.
     */
    duplicate(id) {
      const shape = s.shapes.find((item) => item.id === id);
      if (!shape || shape.kind !== "polygon") {
        return false;
      }
      const made = withRings({ ...shape, id: nextBoxId(s.taken), source: "human" }, moveRings(ringsOf(shape), DUPLICATE_SHIFT, DUPLICATE_SHIFT));
      s.selectedId = made.id;
      s.picked = new Set();
      commit(s, [...s.shapes, made], "add");
      s.onSelect(made.id);
      return true;
    },
    /**
     * Delete every shape of the image (one undoable change).
     * @returns {boolean} true when there was a shape to delete.
     */
    deleteAll() {
      if (s.shapes.length === 0) {
        return false;
      }
      s.selectedId = null;
      s.picked = new Set();
      s.onSelect(null);
      commit(s, [], "delete");
      return true;
    },
    /**
     * Delete one shape (the Shapes list).
     * @param {string} id - the shape id.
     */
    deleteBox(id) {
      if (s.selectedId === id) {
        s.selectedId = null;
        s.picked = new Set();
        s.onSelect(null);
      }
      commit(s, s.shapes.filter((shape) => shape.id !== id), "delete");
    },
    /**
     * Give the selected shape another class.
     * @param {string} classId - the class id.
     * @returns {boolean} true when a shape changed.
     */
    setClassOfSelected(classId) {
      if (s.brush.painting()) {
        return false;  // a digit during a stroke waits: one stroke is never split in two classes
      }
      const name = s.classOf(classId)?.name ?? "";
      if (s.sam.active()) {
        // click-to-segment: a digit chooses the class of the next mask, never the class of a mask already kept
        if (s.selectedId !== null) {
          select(s, null);
        }
        say(s, "ui.sam.class", { name });
        s.sam.refresh();
        return false;
      }
      const shape = s.shapes.find((item) => item.id === s.selectedId);
      if (!shape || shape.class_id === classId) {
        if (s.draft !== null) {
          drawDraft(s);
        }
        if (s.brush.active()) {
          say(s, "ui.brush.class.brush", { name });
        }
        paintHud(s);
        return false;
      }
      commit(s, s.shapes.map((item) => (item.id === shape.id ? { ...item, class_id: classId } : item)), "class");
      if (s.brush.active()) {
        say(s, shape.kind === "mask" ? "ui.brush.class.selected" : "ui.brush.class.brush", { name });
      }
      return true;
    },
    /**
     * Select the next or the previous shape (Tab and Shift+Tab).
     * @param {number} step - 1 or -1.
     * @returns {Object|null} the shape now selected.
     */
    walk(step) {
      if (s.shapes.length === 0) {
        return null;
      }
      const index = s.shapes.findIndex((shape) => shape.id === s.selectedId);
      const next = index === -1 ? (step > 0 ? 0 : s.shapes.length - 1) : (index + step + s.shapes.length) % s.shapes.length;
      select(s, s.shapes[next].id);
      return s.shapes[next];
    }
  };
}

/**
 * The methods of the editor that belong to the tools and the view: the tool, the zoom, the fill, the peek and Esc.
 * @param {Object} s - the state of the editor.
 * @returns {Object} the methods.
 */
export function toolsApi(s) {
  return {
    hud: s.hint,
    options: s.options,
    /**
     * Change the tool; a polygon being drawn is dropped.
     * @param {"select"|"polygon"|"brush"|"eraser"|"pan"} next - the tool.
     */
    setTool(next) {
      if (next !== s.tool && next !== "pan") {
        s.draft = null;
      }
      s.tool = next;
      s.gesture = null;
      s.edgeHover = null;
      s.swatch.hidden = true;
      showSnap(s, null);
      s.brush.setTool(next);
      s.sam.setTool(next);
      s.polygonOptions.hidden = s.brush.active() || s.sam.active();
      s.surface.dataset.tool = next;
      render(s);
    },
    tool: () => s.tool,
    /**
     * Keep the lines a constant number of screen pixels.
     * @param {number} zoom - the zoom of the canvas (1 is "fit").
     */
    setZoom(zoom) {
      s.host.style.setProperty("--zoom", String(zoom));
      render(s);
      s.brush.setZoom();
    },
    /**
     * Set the fill of the shapes.
     * @param {number} percent - 0 to 100.
     */
    setFill(percent) {
      s.host.style.setProperty("--box-fill", String(percent));
      s.fillShare = percent / 100;
      drawMasks(s);
    },
    /**
     * Hide every overlay while H is held, to see the raw pixels.
     * @param {boolean} on - true to hide.
     */
    setPeek(on) {
      s.host.classList.toggle("is-peek", on);
    },
    /**
     * Stop what is going on (Esc): a drag, the polygon being drawn, then the picked vertices.
     * @returns {boolean} true when there was something to stop.
     */
    cancel() {
      if (s.sam.escape() || s.brush.escape()) {
        return true;
      }
      if (s.gesture !== null) {
        if (s.gesture.base) {
          s.shapes = s.gesture.base;
        }
        s.gesture = null;
        showSnap(s, null);
        render(s);
        return true;
      }
      if (s.draft !== null) {
        s.draft = null;
        showSnap(s, null);
        render(s);
        return true;
      }
      if (s.picked.size > 0) {
        s.picked = new Set();
        render(s);
        return true;
      }
      return false;
    }
  };
}

/**
 * The methods of the editor for masks: the brush, click-to-segment and the mask a save sends.
 * @param {Object} s - the state of the editor.
 * @returns {Object} the methods.
 */
export function masksApi(s) {
  return {
    brush: s.brush,
    sam: s.sam,
    /**
     * Give click-to-segment the image on screen and the next one (it prepares them).
     * @param {string|null} id - the image.
     * @param {string|null} next - the next image, or null.
     */
    segmentImage: (id, next) => s.sam.setImage(id, next),
    /**
     * Draw the option strip of click-to-segment again (the suggestions of the image changed).
     */
    refreshSegment: () => s.sam.refresh(),
    /**
     * Give the PNG a save sends for a mask: none when its pixels are the stored ones.
     * @param {Object} item - the mask as saved now.
     * @param {Object|null} before - the same mask at the last save, or null when it is new.
     * @param {string} url - the address of its stored PNG (its image may no longer be on screen).
     * @returns {Promise<string|null>} the PNG in base64, or null.
     */
    async maskPng(item, before, url) {
      if (!maskChanged(item, before)) {
        return null;
      }
      const bits = await s.layer.pixelsOf(item, url);
      return bits ? s.layer.encode(bits) : null;
    }
  };
}

/**
 * The methods of the editor for the vertices: nudging, a square at the centre of the view and deleting vertices.
 * @param {Object} s - the state of the editor.
 * @returns {Object} the methods.
 */
export function pointsApi(s) {
  return {
    /**
     * Move the picked vertices, or the whole selected polygon, by some pixels of the image (arrow keys).
     * @param {number} dx - pixels to the right.
     * @param {number} dy - pixels down.
     * @returns {boolean} true when something moved.
     */
    nudge(dx, dy) {
      const polygon = selectedPolygon(s);
      if (polygon === null) {
        return false;
      }
      const rx = dx / s.size.width;
      const ry = dy / s.size.height;
      if (s.picked.size > 0) {
        const keys = [...s.picked].map(readVertexKey);
        changeRings(s, polygon, ringsOf(polygon).map((ring, at) => moveVertices(ring, keys.filter(([r]) => r === at).map(([, i]) => i), rx, ry)), "point");
      } else {
        changeRings(s, polygon, moveRings(ringsOf(polygon), rx, ry), "move");
      }
      return true;
    },
    /**
     * Polygons have no corner to resize from (Ctrl and the arrow keys do nothing).
     * @returns {boolean} false.
     */
    resizeBy: () => false,
    /**
     * Add a square polygon of the current class in the middle of what is on screen (the keyboard way to draw; its
     * vertices are then moved with `,`, `.` and the arrows).
     * @param {{x: number, y: number, w: number, h: number}} view - the visible part of the image, relative.
     */
    addAtCentre(view) {
      const item = s.currentClass();
      if (!item) {
        return;
      }
      const w = view.w * NEW_SHARE;
      const h = view.h * NEW_SHARE;
      const x = view.x + (view.w - w) / 2;
      const y = view.y + (view.h - h) / 2;
      const polygon = withRings({ id: nextBoxId(s.taken), kind: "polygon", class_id: item.id, source: "human" }, [[[x, y], [x + w, y], [x + w, y + h], [x, y + h]]]);
      s.draft = null;
      s.selectedId = polygon.id;
      s.picked = new Set();
      commit(s, [...s.shapes, polygon], "add");
      s.onSelect(s.selectedId);
    },
    /**
     * Delete the picked vertices of the selected polygon (a hole goes away with its third vertex; the outer ring
     * keeps three), or else the selected shape.
     * @returns {boolean} true when the key was used.
     */
    deleteSelected() {
      if (s.selectedId === null) {
        return false;
      }
      const polygon = selectedPolygon(s);
      if (polygon !== null && s.picked.size > 0) {
        const keys = [...s.picked].map(readVertexKey);
        const rings = [];
        let short = false;
        ringsOf(polygon).forEach((ring, at) => {
          const gone = new Set(keys.filter(([r]) => r === at).map(([, i]) => i));
          const kept = ring.filter((_, index) => !gone.has(index));
          if (gone.size > 0 && kept.length < MIN_POINTS) {
            if (at === 0) {
              short = true;
              rings.push(ring);
            }
            return;  // a hole with fewer than three vertices is gone
          }
          rings.push(kept);
        });
        if (short) {
          say(s, "ui.shapes.needs_three");
          return true;
        }
        s.picked = new Set();
        changeRings(s, polygon, rings, "point");
        return true;
      }
      const id = s.selectedId;
      s.selectedId = null;
      s.picked = new Set();
      commit(s, s.shapes.filter((shape) => shape.id !== id), "delete");
      s.onSelect(null);
      return true;
    }
  };
}

/**
 * The methods of the editor for the polygon being drawn: closing it, the vertices and the Add and Cut modes.
 * @param {Object} s - the state of the editor.
 * @returns {Object} the methods.
 */
export function drawApi(s) {
  return {
    /**
     * Tell whether a polygon is being drawn.
     * @returns {boolean} true while drawing.
     */
    drawing: () => s.draft !== null,
    /**
     * Close the polygon being drawn (Enter).
     * @returns {boolean} true when a polygon was being drawn (closed, or the HUD says why not).
     */
    closeDraft() {
      if (s.draft === null) {
        return false;
      }
      close(s);
      return true;
    },
    removeLastPoint: () => removeLastPoint(s),
    /**
     * Pick the next or the previous vertex of the selected polygon (`.` and `,`), round all its rings.
     * @param {number} step - 1 or -1.
     * @returns {{index: number, total: number}|null} the vertex now picked (1-based) and the number of vertices, or
     *   null when no polygon is selected.
     */
    walkPoint(step) {
      const polygon = selectedPolygon(s);
      if (polygon === null) {
        return null;
      }
      const keys = ringsOf(polygon).flatMap((ring, at) => ring.map((_, index) => vertexKey(at, index)));
      const last = [...s.picked].pop();
      const now = last === undefined ? (step > 0 ? 0 : keys.length - 1) : (keys.indexOf(last) + step + keys.length) % keys.length;
      s.picked = new Set([keys[now]]);
      drawHandles(s);
      paintHud(s);
      return { index: now + 1, total: keys.length };
    },
    /**
     * Add a vertex in the middle of the edge after the picked vertex and pick it (Enter: the keyboard way to add a
     * vertex).
     * @returns {boolean} true when a vertex was added.
     */
    insertPoint() {
      const polygon = selectedPolygon(s);
      if (polygon === null || s.picked.size !== 1) {
        return false;
      }
      const [ringIndex, index] = readVertexKey([...s.picked][0]);
      const rings = ringsOf(polygon).map((ring, at) => (at === ringIndex ? withVertex(ring, index, edgeMiddle(ring, index)) : ring));
      s.picked = new Set([vertexKey(ringIndex, index + 1)]);
      changeRings(s, polygon, rings, "point");
      return true;
    },
    /**
     * Tell how many vertices of the selected polygon are picked.
     * @returns {number} the number (0 when none).
     */
    pickedPoints: () => s.picked.size,
    mode: () => s.mode,
    setMode: (next) => setMode(s, next),
    /**
     * Switch between Add and Cut (`M`).
     * @returns {"add"|"cut"} the mode now.
     */
    toggleMode() {
      setMode(s, s.mode === "add" ? "cut" : "add");
      return s.mode;
    }
  };
}
