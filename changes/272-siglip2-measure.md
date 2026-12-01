- SigLIP 2 memory family measured on Magnetic Tile (#272): with 20 examples per class and 1,224 reference
  images, macro-F1 0.59 (0.53 to 0.65) for `cls-memory-siglip2` against 0.63 (0.57 to 0.68) for
  `cls-memory-dinov2` ViT-S/14, Compare verdict No clear difference, at several times the embedding cost on CPU;
  written in `docs/models/classification.md`, where DINOv2 stays the recommended family.
