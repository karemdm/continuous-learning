- New region family `sem-matching-gfsam` (experimental, GPU only): GF-SAM style, a graph over the DINOv2 matches
  of a few of your masks picks the point prompts and SAM 2.1 cuts the region, with no training; it reuses the SAM
  2.1 and DINOv2 components and their downloads. The choice of the example images of a class is shared with
  `sem-matching-seggpt` (`workers/_shots.py`), unchanged for SegGPT.
