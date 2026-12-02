- ONNX export of memory versions (#448): a version of a memory classification family (`cls-memory-dinov2`,
  `cls-memory-siglip2`, `cls-memory-timm`) exports like a fine-tuned one, from Models > Versions or `POST
  .../models/{n}/export`. The learning keeps the head of each version (`models/m<N>/head.npz`), and the export
  fuses the backbone (same size and rotation averaging) with that head into one `model.onnx` whose outputs are
  the scores of the classes and the distance to the nearest examples; `model.json` carries the classes, the
  preprocessing and the thresholds of the levels. A version learned before the head was kept is refused with
  `model_not_exportable` (409, pt and en).
