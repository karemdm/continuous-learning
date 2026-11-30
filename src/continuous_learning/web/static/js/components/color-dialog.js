/**
 * Dialog to choose the colour of a class: the 12 palette colours (the quick choice), or any colour with the
 * continuous picker behind "More colours" or by typing a `#rrggbb`.
 * The swatches are radio buttons (arrow keys move, the chosen one has a check mark), so it works by keyboard.
 * @module components/color-dialog
 */

import { openDialog } from "../shell/dialog.js";
import { el } from "../shell/dom.js";
import { t } from "../shell/i18n.js";
import { icon } from "../shell/icons.js";
import { paletteColors } from "./class-chip.js";
import { isHex } from "./color-math.js";
import { createColorPicker } from "./color-picker.js";

/**
 * Open the colour dialog.
 * @param {Object} options - what to show.
 * @param {string} options.title - the (translated) title.
 * @param {string} options.confirm - the (translated) text of the button that keeps the colour.
 * @param {string|null} options.current - the colour to start from, or null for "automatic".
 * @returns {Promise<string|null>} the colour chosen (lower case `#rrggbb`), or null when closed without one.
 */
export function chooseColor({ title, confirm, current }) {
  return new Promise((resolve) => {
    let chosen = current ? current.toLowerCase() : null;
    let result = null;
    const swatches = [];
    const group = el("div", { class: "swatches", role: "radiogroup", "aria-label": t("ui.color.palette") });
    const hex = el("input", {
      id: "color-hex",
      class: "input input-hex",
      type: "text",
      value: chosen ?? "",
      placeholder: "#rrggbb",
      maxlength: "7",
      autocomplete: "off",
      spellcheck: "false",
      "aria-describedby": "color-error",
    });
    const preview = el("span", { class: "color-preview", "aria-hidden": "true" });
    const error = el("p", { id: "color-error", class: "field-error", role: "alert" });
    const picker = createColorPicker({
      color: chosen,
      onChange: (color) => {
        chosen = color;
        hex.value = color;
        hex.removeAttribute("aria-invalid");
        error.textContent = "";
        paint();
      },
    });
    picker.element.id = "color-picker";
    picker.element.hidden = true;
    const more = el("button", {
      type: "button",
      class: "btn btn-secondary color-more",
      "aria-expanded": "false",
      "aria-controls": "color-picker",
      text: t("ui.color.more"),
      onclick: () => {
        const open = picker.element.hidden;
        picker.element.hidden = !open;
        more.setAttribute("aria-expanded", String(open));
        more.textContent = open ? t("ui.color.fewer") : t("ui.color.more");
      },
    });

    /** Show the chosen colour in the swatches (roving tab stop), the preview and the field. */
    function paint() {
      const inPalette = swatches.some((swatch) => swatch.dataset.color === chosen);
      for (const swatch of swatches) {
        const on = swatch.dataset.color === chosen;
        swatch.setAttribute("aria-checked", String(on));
        swatch.tabIndex = (inPalette ? on : swatch === swatches[0]) ? 0 : -1;
      }
      preview.style.setProperty("--c", chosen ?? "transparent");
      preview.classList.toggle("is-empty", chosen === null);
    }

    for (const color of paletteColors()) {
      const swatch = el(
        "button",
        {
          type: "button",
          role: "radio",
          class: "swatch",
          style: `--c: ${color}`,
          "data-color": color,
          "aria-label": color,
          title: color,
          onclick: () => {
            chosen = color;
            hex.value = color;
            picker.set(color);
            hex.removeAttribute("aria-invalid");
            error.textContent = "";
            paint();
          },
        },
        icon("check"),
      );
      swatches.push(swatch);
      group.append(swatch);
    }
    group.addEventListener("keydown", (event) => {
      const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key];
      const index = swatches.indexOf(document.activeElement);
      if (step === undefined || index < 0) {
        return;
      }
      event.preventDefault();
      const next = swatches[(index + step + swatches.length) % swatches.length];
      next.focus();
      next.click();
    });
    hex.addEventListener("input", () => {
      const text = hex.value.trim();
      if (isHex(text)) {
        chosen = text.toLowerCase();
        picker.set(chosen);
        hex.removeAttribute("aria-invalid");
        error.textContent = "";
      }
      paint();
    });

    /**
     * Keep the colour when it is valid.
     * @returns {boolean} false (keeps the dialog open) when the typed colour is not a `#rrggbb` or none is chosen.
     */
    function confirmColor() {
      const text = hex.value.trim();
      if (text !== "" && !isHex(text)) {
        error.textContent = t("error.invalid_color", { value: text });
        hex.setAttribute("aria-invalid", "true");
        hex.focus();
        return false;
      }
      if (chosen === null) {
        error.textContent = t("ui.color.pick_one");
        return false;
      }
      result = chosen;
      return true;
    }

    hex.addEventListener("keydown", (event) => {
      if (event.key === "Enter") {
        event.preventDefault();
        event.target.closest("dialog").querySelector(".btn-primary").click();
      }
    });

    const body = el(
      "div",
      { class: "color-dialog" },
      el("p", { class: "field-label", text: t("ui.color.palette") }),
      group,
      more,
      picker.element,
      el("label", { class: "field-label", for: "color-hex", text: t("ui.color.custom") }),
      el("div", { class: "color-custom" }, preview, hex),
      error,
    );
    paint();
    openDialog({
      title,
      body,
      initialFocus: '.swatch[tabindex="0"]',
      actions: [{ label: confirm, kind: "primary", onClick: confirmColor }],
      onClose: () => resolve(result),
    });
  });
}
