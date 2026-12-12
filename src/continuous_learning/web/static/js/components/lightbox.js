/**
 * A simple lightbox: one image at its original size (fitted to the screen) with its name, size and dimensions,
 * previous and next buttons (and the arrow keys), a visible Close button, Esc, and the focus given back to the
 * grid when it closes.
 *
 * The thumbnail shows at once and is replaced by the original when it has loaded, so moving between images
 * feels immediate. Going past the last loaded image asks the grid for the next page. The label of the image
 * (`marks`, from `label-overlay.js`: its class, boxes, or polygons and masks) is drawn over the picture, following
 * its size, with its **Show labels** check in the head. Nothing is edited here: **Open in Label** closes it and
 * opens the image on the Label screen.
 * @module components/lightbox
 */

import { el } from "../shell/dom.js";
import { formatNumber } from "../shell/format.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";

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
 * Open the lightbox.
 * @param {Object} options - what to show.
 * @param {number} options.index - the position of the image to open.
 * @param {Function} options.imageAt - gives the image at a position (null when it is not loaded).
 * @param {Function} options.total - gives how many images the grid has in all.
 * @param {Function} options.loadMore - asks the grid for the next page; resolves when it was added.
 * @param {Function} options.onClose - called once when it closed, with the position last shown.
 * @param {{element: HTMLElement, control: HTMLElement, show: Function}} [options.marks] - the overlay of the label to
 *   draw over each image (`createLabelOverlay`); none draws nothing.
 * @param {Function} [options.describe] - gives what an image is (its class, Kept to measure or its suggestion) to
 *   say next to its name; none shows only the name, position and size.
 * @param {Function} [options.openInLabel] - opens an image on the Label screen (after the lightbox closed); none
 *   hides **Open in Label**.
 * @param {{element: HTMLElement, show: Function}} [options.extra] - a part shown under the picture and given each
 *   image shown (the tags of the image); none for nothing.
 */
export function openLightbox({ index, imageAt, total, loadMore, onClose, marks = null, describe = () => "", extra = null, openInLabel = null }) {
  let current = index;
  let token = 0;
  const title = el("h2", { class: "lightbox-title", id: "lightbox-title" });
  const meta = el("p", { class: "muted lightbox-meta", id: "lightbox-meta", "aria-live": "polite" });
  const picture = el("img", { class: "lightbox-img", alt: "", decoding: "async" });
  const previous = el("button", { type: "button", class: "btn btn-secondary lightbox-nav", "aria-label": t("ui.data.lightbox.previous") }, icon("back"));
  const next = el("button", { type: "button", class: "btn btn-secondary lightbox-nav", "aria-label": t("ui.data.lightbox.next") }, icon("open"));
  const closeX = el("button", { type: "button", class: "btn btn-secondary btn-icon", "aria-label": t("ui.close") }, icon("close"));
  const closeText = el("button", { type: "button", class: "btn btn-secondary", text: t("ui.close") });
  const toLabel = el("button", { type: "button", class: "btn btn-primary", hidden: !openInLabel, text: t("ui.data.lightbox.open_in_label") });
  const dialog = el(
    "dialog",
    { class: "lightbox", role: "dialog", "aria-modal": "true", "aria-labelledby": "lightbox-title", "aria-describedby": "lightbox-meta" },
    el("div", { class: "lightbox-head" }, el("div", { class: "lightbox-text" }, title, meta), el("div", { class: "lightbox-tools" }, marks?.control, closeX)),
    el("div", { class: "lightbox-stage" }, previous, el("figure", { class: "lightbox-figure" }, picture, ...(marks ? [marks.element] : [])), next),
    el("div", { class: "lightbox-foot" }, extra?.element, el("div", { class: "lightbox-actions" }, closeText, toLabel)),
  );

  if (marks) {
    new ResizeObserver(() => fitMarks(marks, picture)).observe(picture);
  }

  /**
   * Show the image at the current position.
   */
  const show = () => {
    const image = imageAt(current);
    if (!image) {
      return;
    }
    token += 1;
    const mine = token;
    title.textContent = image.name;
    meta.textContent = [
      t("ui.data.lightbox.position", { index: formatNumber(current + 1), total: formatNumber(total()) }),
      t("ui.data.lightbox.dimensions", { width: formatNumber(image.width), height: formatNumber(image.height) }),
      describe(image),
    ].filter(Boolean).join(" · ");
    picture.alt = image.name;
    picture.classList.add("is-loading");
    picture.src = `/api/images/${image.id}/thumb`;
    const original = new Image();
    original.addEventListener("load", () => {
      if (mine === token) {
        picture.src = original.src;
        picture.classList.remove("is-loading");
      }
    });
    original.src = `/api/images/${image.id}/file`;
    marks?.show(image);
    extra?.show(image);
    previous.disabled = current === 0;
    next.disabled = current >= total() - 1;
  };

  /**
   * Go to another image, loading the next page of the grid when needed.
   * @param {number} step - -1 for the previous image, 1 for the next one.
   */
  const move = async (step) => {
    const target = current + step;
    if (target < 0 || target >= total()) {
      return;
    }
    if (!imageAt(target)) {
      await loadMore();
    }
    if (imageAt(target)) {
      current = target;
      show();
    }
  };

  previous.addEventListener("click", () => move(-1));
  next.addEventListener("click", () => move(1));
  closeX.addEventListener("click", () => dialog.close());
  closeText.addEventListener("click", () => dialog.close());
  toLabel.addEventListener("click", () => {
    const image = imageAt(current);
    dialog.close();
    openInLabel(image);
  });
  dialog.addEventListener("keydown", (event) => {
    if (event.target.closest("input, textarea")) {
      return;  // the arrows move the caret of a box (the tag box), not the image
    }
    if (event.key === "ArrowLeft") {
      event.preventDefault();
      move(-1);
    } else if (event.key === "ArrowRight") {
      event.preventDefault();
      move(1);
    }
  });
  dialog.addEventListener("click", (event) => {
    if (event.target === dialog) {
      dialog.close();
    }
  });
  dialog.addEventListener("close", () => {
    dialog.remove();
    onClose(current);
  });

  document.body.append(dialog);
  dialog.showModal();
  show();
  closeText.focus();
}
