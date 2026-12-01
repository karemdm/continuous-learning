- SigLIP 2 memory family (#272): `cls-memory-siglip2` learns from examples like `cls-memory-dinov2` (frozen
  embeddings, prototype, ridge or k-NN head chosen as before, Likely / Uncertain / Don't know, measure on the
  reference labels) with the SigLIP 2 ViT-B/16 image tower as the backbone. It is listed by `GET
  /api/families` and in the family step of Models > Train, and the first learning asks for the consent to
  download its weights. `POST .../learn` takes `family` (default `cls-memory-dinov2`, so Label and Data learn
  as before) and the card records the family that learned; a family that does not learn from examples is
  refused with `family_not_memory` (422, pt and en).
