- New region family `sem-matching-matcher` (experimental, GPU only, research only): Matcher style, the patches
  of a few of your masks are matched one to one with those of a new image, sets of the matched points prompt SAM
  2.1, and the masks closest to the examples are joined, with no training. It shares the worker, the shots and
  the SAM 2.1 and DINOv2 components with `sem-matching-gfsam`, unchanged for GF-SAM. Its code is for academic
  use, so its versions carry the research-only mark.
