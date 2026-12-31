/**
 * Line icons for the scripts (24 px grid, drawn with `currentColor`), the same style as `_icons.html`.
 * They carry no text: the label is always next to them or in the `aria-label` of the button.
 * @module shell/icons
 */

const SVG = "http://www.w3.org/2000/svg";

const PATHS = {
  folder: "M3 7a2 2 0 0 1 2-2h4l2 2h8a2 2 0 0 1 2 2v8a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z",
  plus: "M12 5v14M5 12h14",
  edit: "M4 20h4L19 9a2.8 2.8 0 0 0-4-4L4 16zM14 6l4 4",
  trash: "M4 7h16M10 11v6M14 11v6M6 7l1 12a2 2 0 0 0 2 2h6a2 2 0 0 0 2-2l1-12M9 7V4h6v3",
  up: "M6 15l6-6 6 6",
  down: "M6 9l6 6 6-6",
  grip: "M8 6a1 1 0 1 0 2 0a1 1 0 1 0-2 0M14 6a1 1 0 1 0 2 0a1 1 0 1 0-2 0M8 12a1 1 0 1 0 2 0a1 1 0 1 0-2 0M14 12a1 1 0 1 0 2 0a1 1 0 1 0-2 0M8 18a1 1 0 1 0 2 0a1 1 0 1 0-2 0M14 18a1 1 0 1 0 2 0a1 1 0 1 0-2 0",
  more: "M4 12a1 1 0 1 0 2 0a1 1 0 1 0-2 0M11 12a1 1 0 1 0 2 0a1 1 0 1 0-2 0M18 12a1 1 0 1 0 2 0a1 1 0 1 0-2 0",  // three dots of r=1: with the stroke they weigh as the lines
  open: "M5 12h14M13 6l6 6-6 6",
  back: "M19 12H5M11 6l-6 6 6 6",
  check: "M5 12l5 5 9-10",
  complete: "M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18M8 12l3 3 5-6",  // Mark complete: not the check of Done
  status_progress: "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18zM12 3v18M12 3a9 9 0 0 1 0 18z",
  status_none: "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18z",
  palette: "M12 3a9 9 0 1 0 0 18c1.5 0 2-1 2-2 0-1.5-1-1.5-1-3 0-1 1-2 2-2h3a3 3 0 0 0 3-3c0-4.5-4-8-9-8z",
  warning: "M12 4l9 16H3zM12 10v4M12 17h.01",
  geometry: "M4 5h16v14H4zM12 8.5v4.5M12 16h.01",  // a box with a problem of geometry: never the triangle of Uncertain
  no_object: "M5 5h14v14H5zM5 19L19 5",  // an image marked with no object where a version found one
  image: "M5 4h14a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V6a2 2 0 0 1 2-2zM7.5 10a1.5 1.5 0 1 0 3 0a1.5 1.5 0 1 0-3 0M21 16l-5-5-8 8",  // the Data section of the sidebar
  film: "M5 4h14a1 1 0 0 1 1 1v14a1 1 0 0 1-1 1H5a1 1 0 0 1-1-1V5a1 1 0 0 1 1-1zM8 4v16M16 4v16M4 8h4M4 12h4M4 16h4M16 8h4M16 12h4M16 16h4",  // a video
  tag: "M3 12V4h8l10 10-8 8zM6.3 8.5a1.2 1.2 0 1 0 2.4 0a1.2 1.2 0 1 0-2.4 0",  // the Label section of the sidebar
  lock: "M6 11h12v9H6zM8 11V8a4 4 0 0 1 8 0v3",
  tasks: "M4 6h16M4 12h16M4 18h10",
  upload: "M12 16V4M7 9l5-5 5 5M4 16v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3",
  download: "M12 4v12M7 11l5 5 5-5M4 16v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3",
  close: "M6 6l12 12M18 6L6 18",
  zoom: "M11 4a7 7 0 1 0 0 14 7 7 0 0 0 0-14zM21 21l-5-5M11 8v6M8 11h6",
  copy: "M8 8h12v12H8zM4 16V4h12",
  compare: "M9 4H5v16h4M15 4h4v16h-4M12 2v20",  // two halves of one frame: Compare, never the copy squares
  eye: "M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12zM12 9a3 3 0 1 0 0 6 3 3 0 0 0 0-6z",
  eye_off: "M3 3l18 18M10.6 6.1A9.8 9.8 0 0 1 12 6c6 0 10 6 10 6a17 17 0 0 1-3 3.6M6.5 7.5C3.8 9.3 2 12 2 12s4 6 10 6a9.7 9.7 0 0 0 3.5-.7M9.9 9.9a3 3 0 0 0 4.2 4.2",
  stop: "M6 6h12v12H6z",
  pause: "M8 5v14M16 5v14",
  undo: "M9 14L4 9l5-5M4 9h10a6 6 0 0 1 0 12h-3",
  fit: "M4 9V4h5M20 9V4h-5M4 15v5h5M20 15v5h-5",
  expand: "M14 4h6v6M20 4l-6 6M10 20H4v-6M4 20l6-6",  // full screen
  collapse: "M20 10h-6V4M14 10l6-6M4 14h6v6M10 14l-6 6",  // leave full screen
  minus: "M5 12h14",
  sliders: "M4 7h10M18 7h2M4 17h2M10 17h10M14 7a2 2 0 1 0 4 0a2 2 0 1 0-4 0M6 17a2 2 0 1 0 4 0a2 2 0 1 0-4 0",  // project settings and filters, as the sidebar
  queue: "M4 5h16v4H4zM4 11h16v4H4zM4 17h16v3H4z",
  keyboard: "M3 6h18v12H3zM7 10h.01M11 10h.01M15 10h.01M7 14h10",
  search: "M10.5 4a6.5 6.5 0 1 0 0 13 6.5 6.5 0 0 0 0-13zM20 20l-4.9-4.9",
  question: "M12 3l9 9-9 9-9-9zM10.2 10.4a1.9 1.9 0 1 1 2.7 1.7c-.6.3-.9.7-.9 1.3M12 15.9h.01",
  help: "M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18zM9.6 9.7a2.4 2.4 0 1 1 3.4 2.2c-.7.4-1 .8-1 1.5M12 16.6h.01",
  theme: "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18zM12 3v18",
  theme_system: "M4 5h16a1 1 0 0 1 1 1v10a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V6a1 1 0 0 1 1-1zM9 21h6M12 17v4",
  theme_light: "M12 8a4 4 0 1 0 0 8 4 4 0 0 0 0-8zM12 2v2M12 20v2M2 12h2M20 12h2M4.9 4.9l1.4 1.4M17.7 17.7l1.4 1.4M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4",
  theme_dark: "M20 14.5A8 8 0 0 1 9.5 4 8 8 0 1 0 20 14.5z",
  language: "M12 3a9 9 0 1 0 0 18 9 9 0 0 0 0-18zM3 12h18M12 3c3 3 3 15 0 18M12 3c-3 3-3 15 0 18",
  pointer: "M5 3l14 8-6 2-3 6z",
  box: "M7 4H4v3M17 4h3v3M7 20H4v-3M17 20h3v-3M8 8h8v8H8z",
  polygon: "M5 8l7-4 7 5-3 10-9-2zM3.4 8a1.6 1.6 0 1 0 3.2 0a1.6 1.6 0 1 0-3.2 0M10.4 4a1.6 1.6 0 1 0 3.2 0a1.6 1.6 0 1 0-3.2 0M17.4 9a1.6 1.6 0 1 0 3.2 0a1.6 1.6 0 1 0-3.2 0M14.4 19a1.6 1.6 0 1 0 3.2 0a1.6 1.6 0 1 0-3.2 0M5.4 17a1.6 1.6 0 1 0 3.2 0a1.6 1.6 0 1 0-3.2 0",
  brush: "M20 4L11 13M9.5 12.5l2 2M8.5 14.5c-2 0-3.5 1.5-3.5 3.5 0 1.2-.8 2-2 2 1.3 1 2.8 1 4 1 2.2 0 4-1.8 4-4z",
  eraser: "M14 4l6 6-9 9H6l-3-3zM9 9l6 6M11 19h9",
  segment: "M4 3l11 6-5 1.5L7.5 16zM16 14v6M13 17h6M19 3l.7 1.8L21.5 5.5l-1.8.7L19 8l-.7-1.8-1.8-.7 1.8-.7z",
  hand: "M8 13V5.5a1.5 1.5 0 0 1 3 0V11M11 10V4.5a1.5 1.5 0 0 1 3 0V11M14 10.5V6a1.5 1.5 0 0 1 3 0v8a7 7 0 0 1-7 7h-.5a6 6 0 0 1-4.6-2.2L3.3 16a1.6 1.6 0 0 1 2.4-2.1L8 16",
  redo: "M15 14l5-5-5-5M20 9H10a6 6 0 0 0 0 12h3",
  person: "M12 4a4 4 0 1 0 0 8 4 4 0 0 0 0-8zM4 21a8 8 0 0 1 16 0",
  models: "M12 3l8 4.5v9L12 21l-8-4.5v-9zM12 12l8-4.5M12 12v9M12 12L4 7.5",  // the cube of the sidebar and the bottom bar
  layers: "M12 3l9 5-9 5-9-5zM3 13l9 5 9-5",
  scatter: "M3 3v18h18M7 15a1 1 0 1 0 2 0a1 1 0 1 0-2 0M10 9a1 1 0 1 0 2 0a1 1 0 1 0-2 0M14 12a1 1 0 1 0 2 0a1 1 0 1 0-2 0M17 6a1 1 0 1 0 2 0a1 1 0 1 0-2 0",  // the map: images as points
  evaluate: "M4 20V10M10 20V4M16 20v-7M22 20H2",  // the bar chart of the Evaluate section, as the sidebar
  bookmark: "M6 3h12v18l-6-4.5L6 21z",  // the views of the Data page (filters saved with a name)
  flag: "M5 21V4M5 4h12l-2.5 4.5L17 13H5",  // an image flagged to look at again
  note: "M20 15a2 2 0 0 1-2 2H8l-4 4V6a2 2 0 0 1 2-2h12a2 2 0 0 1 2 2zM8 9h8M8 13h5",  // a note of an annotator on an image
  x_circle: "M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18zM9.2 9.2l5.6 5.6M14.8 9.2l-5.6 5.6",
  info: "M12 21a9 9 0 1 0 0-18 9 9 0 0 0 0 18zM12 11v5M12 7.8h.01",
  spinner: "M12 3a9 9 0 1 0 9 9",
  bolt: "M13 3L5 14h6l-1 7 8-11h-6z",
  hourglass: "M6 3h12M6 21h12M7 3v4l5 5-5 5v4M17 3v4l-5 5 5 5v4",
  sparkle: "M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8zM19 16l.8 2.2L22 19l-2.2.8L19 22l-.8-2.2L16 19l2.2-.8z",
};

/**
 * Build an icon.
 * @param {string} name - one of the keys of PATHS, for example "plus".
 * @returns {SVGSVGElement} the decorative `<svg class="icon">` (hidden from screen readers).
 */
export function icon(name) {
  const svg = document.createElementNS(SVG, "svg");
  for (const [key, value] of Object.entries({
    class: "icon",
    viewBox: "0 0 24 24",
    width: "24",
    height: "24",
    fill: "none",
    stroke: "currentColor",
    "stroke-width": "2",
    "stroke-linecap": "round",
    "stroke-linejoin": "round",
    "aria-hidden": "true",
    focusable: "false",
  })) {
    svg.setAttribute(key, value);
  }
  const path = document.createElementNS(SVG, "path");
  path.setAttribute("d", PATHS[name] ?? PATHS.folder);
  svg.append(path);
  return svg;
}
