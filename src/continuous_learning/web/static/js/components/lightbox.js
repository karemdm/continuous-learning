/**
 * A simple lightbox: one image at its original size (fitted to the screen) with its name, size and dimensions,
 * previous and next buttons (and the arrow keys), a visible Close button, Esc, and the focus given back to the
 * grid when it closes. A change of screen (the browser's Back) closes it too.
 *
 * The thumbnail shows at once and is replaced by the picture at the size of a screen (the original for a smaller one) once it
 * is decoded (a big image shows no blank stage and is never sent whole), so moving between images
 * feels immediate. Going past the last loaded image asks the grid for the next page. The label of the image
 * (`marks`, from `label-overlay.js`: its class, boxes, or polygons and masks) is drawn over the picture, following
 * its size, with its **Show labels** check in the head; each image is read again as it shows, so a label saved
 * elsewhere since the grid read it is told and drawn. Nothing is edited here: **Open in Label** closes it and
 * opens the image on the Label screen.
 * @module components/lightbox
 */

import { api, errorText } from "../shell/api.js";
import { closeAndClean } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { formatNumber, videoFrameText } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";

/** How many times a small picture is enlarged at most (a 64 px image reads at 256 px, not blurred over the stage). */
const MAX_ENLARGE = 4;

/**
 * Give the marks the size of the picture on screen (the thumbnail first, then the original).
 * @param {{element: HTMLElement}} marks - the overlay of the label.
 * @param {HTMLImageElement} picture - the picture it covers.
 */
function fitMarks(marks, picture) {
  marks.element.style.inlineSize = `${picture.clientWidth}px`;
  marks.element.style.blockSize = `${picture.clientHeight}px`;
}

/**
 * Give the picture the size the original will fill (its own size, scaled to fit the area; a small one is enlarged
 * up to `MAX_ENLARGE` times), so the thumbnail takes its final place at once and the original only makes it
 * sharper. Without a known size the picture is left to its own.
 * @param {Object} box - the options, the position and the elements of the lightbox.
 */
function fitPicture(box) {
  const { figure, picture, size } = box;
  const { clientWidth: room, clientHeight: height } = figure;
  if (!size || room === 0 || height === 0) {
    picture.style.removeProperty("inline-size");
    picture.style.removeProperty("block-size");
    return;
  }
  const scale = Math.min(MAX_ENLARGE, room / size.width, height / size.height);
  picture.style.inlineSize = `${Math.max(1, Math.round(size.width * scale))}px`;
  picture.style.blockSize = `${Math.max(1, Math.round(size.height * scale))}px`;
}

/**
 * Put the original in place of the thumbnail, unless another image was shown meanwhile.
 * @param {Object} box - the options, the position and the elements of the lightbox.
 * @param {number} mine - the token of the image the original belongs to.
 * @param {HTMLImageElement} original - the original, already decoded.
 */
function swapPicture(box, mine, original) {
  if (mine === box.token) {
    box.picture.src = original.src;
    box.picture.classList.remove("is-loading");
  }
}

/**
 * Say why the picture of an image did not come when the server knows: a file the app does not have (a project from
 * an archive made without the images) says how to bring it back. Any other failure leaves the thumbnail alone.
 * @param {Object} box - the options, the position and the elements of the lightbox.
 * @param {number} mine - the token of the image.
 * @param {string} src - address of the picture.
 */
function tellMissing(box, mine, src) {
  api(src, { quiet: true }).catch((error) => {
    if (mine === box.token && error?.code === "image_file_missing") {
      box.missing.textContent = errorText(error);
      box.missing.hidden = false;
    }
  });
}

/**
 * Say what the image is and draw its label: the line under its name, the overlay and the part under the picture.
 * @param {Object} box - the options, the position and the elements of the lightbox.
 * @param {Object} image - the image shown.
 */
function tell(box, image) {
  const { total, marks, describe, extra, meta } = box;
  meta.textContent = [
    t("ui.data.lightbox.position", { index: formatNumber(box.current + 1), total: formatNumber(total()) }),
    t("ui.data.lightbox.dimensions", { width: formatNumber(image.width), height: formatNumber(image.height) }),
    videoFrameText(image.video),
    describe(image),
  ].filter(Boolean).join(" · ");
  marks?.show(image);
  extra?.show(image);
}

/**
 * Show the image at the current position, then read it again (a label saved elsewhere since the grid read it is
 * told and drawn once it comes, unless another image is shown by then).
 * @param {Object} box - the options, the position and the elements of the lightbox.
 */
function show(box) {
  const { imageAt, total, readAgain, title, picture, previous, next } = box;
  const image = imageAt(box.current);
  if (!image) {
    return;
  }
  box.token += 1;
  const mine = box.token;
  title.textContent = image.name;
  tell(box, image);
  readAgain?.(box.current).then((fresh) => fresh && mine === box.token && tell(box, fresh));
  box.size = image.width > 0 && image.height > 0 ? { width: image.width, height: image.height } : null;
  fitPicture(box);
  picture.alt = image.name;
  picture.classList.add("is-loading");
  picture.src = `/api/images/${image.id}/thumb`;
  box.missing.hidden = true;
  const screen = `/api/images/${image.id}/screen`;
  const original = new Image();
  original.src = screen;
  original.decode().then(
    () => swapPicture(box, mine, original),  // decoded: the swap paints at once, the thumbnail stays till then
    () => tellMissing(box, mine, screen),  // not an image the browser can show: the thumbnail stays
  );
  previous.disabled = box.current === 0;
  next.disabled = box.current >= total() - 1;
}

/**
 * Go to another image, loading the next page of the grid when needed.
 * @param {Object} box - the options, the position and the elements of the lightbox.
 * @param {number} step - -1 for the previous image, 1 for the next one.
 */
async function move(box, step) {
  const target = box.current + step;
  if (target < 0 || target >= box.total()) {
    return;
  }
  if (!box.imageAt(target)) {
    await box.loadMore(target);
  }
  if (box.imageAt(target)) {
    box.current = target;
    show(box);
  }
}

/**
 * Open the lightbox.
 * @param {Object} options - what to show.
 * @param {number} options.index - the position of the image to open.
 * @param {Function} options.imageAt - gives the image at a position (null when it is not loaded).
 * @param {Function} options.total - gives how many images the grid has in all.
 * @param {Function} options.loadMore - asks the grid for the page of a position; resolves when it was read.
 * @param {Function} options.onClose - called once when it closed, with the position last shown.
 * @param {{element: HTMLElement, control: HTMLElement, show: Function}} [options.marks] - the overlay of the label to
 *   draw over each image (`createLabelOverlay`); none draws nothing.
 * @param {Function} [options.describe] - gives what an image is (its class, Kept to measure or its suggestion) to
 *   say next to its name; none shows only the name, position and size.
 * @param {Function} [options.openInLabel] - opens an image on the Label screen (after the lightbox closed); none
 *   hides **Open in Label**.
 * @param {{element: HTMLElement, show: Function}} [options.extra] - a part shown under the picture and given each
 *   image shown (the tags of the image); none for nothing.
 * @param {Function} [options.readAgain] - reads the image of a position again from the server; resolves with it
 *   when it changed since `imageAt` gave it (null when not), so a label saved elsewhere is shown; none trusts
 *   `imageAt`.
 */
export function openLightbox({ index, imageAt, total, loadMore, onClose, marks = null, describe = () => "", extra = null, openInLabel = null, readAgain = null }) {
  const title = el("h2", { class: "lightbox-title", id: "lightbox-title" });
  const meta = el("p", { class: "muted lightbox-meta", id: "lightbox-meta", "aria-live": "polite" });
  const missing = el("p", { class: "lightbox-meta", role: "status", hidden: true });
  const picture = el("img", { class: "lightbox-img", alt: "", decoding: "async" });
  const previous = el("button", { type: "button", class: "btn btn-secondary lightbox-nav", "aria-label": t("ui.data.lightbox.previous") }, icon("back"));
  const next = el("button", { type: "button", class: "btn btn-secondary lightbox-nav", "aria-label": t("ui.data.lightbox.next") }, icon("open"));
  const closeX = el("button", { type: "button", class: "btn btn-secondary btn-icon", "aria-label": t("ui.close") }, icon("close"));
  const closeText = el("button", { type: "button", class: "btn btn-secondary", text: t("ui.close") });
  const toLabel = el("button", { type: "button", class: "btn btn-primary", hidden: !openInLabel, text: t("ui.data.lightbox.open_in_label") });
  const figure = el("figure", { class: "lightbox-figure" }, picture, ...(marks ? [marks.element] : []));
  const dialog = el(
    "dialog",
    { class: "lightbox", role: "dialog", "aria-modal": "true", "aria-labelledby": "lightbox-title", "aria-describedby": "lightbox-meta" },
    el("div", { class: "lightbox-head" }, el("div", { class: "lightbox-text" }, title, meta, missing), el("div", { class: "lightbox-tools" }, marks?.control, closeX)),
    el("div", { class: "lightbox-stage" }, previous, figure, next),
    el("div", { class: "lightbox-foot" }, extra?.element, el("div", { class: "lightbox-actions" }, closeText, toLabel)),
  );

  const box = { imageAt, readAgain, total, loadMore, marks, describe, extra, current: index, token: 0, size: null };
  Object.assign(box, { title, meta, missing, picture, figure, previous, next });
  const fit = new ResizeObserver(() => fitPicture(box));  // a resized window keeps the picture in the area
  fit.observe(figure);
  const fitOverlay = marks ? new ResizeObserver(() => fitMarks(marks, picture)) : null;
  fitOverlay?.observe(picture);
  previous.addEventListener("click", () => move(box, -1));
  next.addEventListener("click", () => move(box, 1));
  const leave = new AbortController();
  const close = closeAndClean(dialog, () => {
    leave.abort();
    fit.disconnect();  // nothing of a closed lightbox stays watched
    fitOverlay?.disconnect();
    onClose(box.current);
  });
  window.addEventListener("hashchange", close, { signal: leave.signal });  // Back must not leave it over the next screen
  closeX.addEventListener("click", close);
  closeText.addEventListener("click", close);
  toLabel.addEventListener("click", () => {
    const image = imageAt(box.current);
    close();
    openInLabel(image);
  });
  dialog.addEventListener("keydown", (event) => {
    if (event.target.closest("input, textarea")) {
      return;  // the arrows move the caret of a box (the tag box), not the image
    }
    if (event.key === "ArrowLeft") {
      event.preventDefault();
      move(box, -1);
    } else if (event.key === "ArrowRight") {
      event.preventDefault();
      move(box, 1);
    }
  });
  dialog.addEventListener("click", (event) => {
    if (event.target === dialog) {
      close();
    }
  });

  document.body.append(dialog);
  dialog.showModal();
  show(box);
  closeText.focus();
}
