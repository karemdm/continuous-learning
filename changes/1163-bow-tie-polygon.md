- A polygon whose outline crosses itself (a "bow tie") is kept when it fills pixels, in the import and in the
  polygon editor, instead of being refused as having no area: its two lobes cancel in the signed area, so a
  ring under one pixel of it is now filled by the even-odd rule before it is refused (#1163).
