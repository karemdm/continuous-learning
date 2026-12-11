# cls-memory-dinov2

Classification by examples, without training the network: DINOv2 describes each image with numbers (embeddings)
and a light head fitted on the examples a person labelled answers for the other images.

## Method

1. **Embeddings.** The component `dinov2` embeds every image once (the class token, L2-normalised); the vectors
   are cached per image and extractor, so adding examples never runs the network again.
2. **Head.** Fitted in NumPy on the examples (the support): `prototype` (cosine to the mean of each class),
   `ridge` (closed form, `lambda` chosen by leave-one-out) or `knn`. `auto` uses ridge, and with 10 or more
   examples in every class keeps the head with the best leave-one-out accuracy.
3. **Levels.** Each answer gets a class, a margin and a level in words (*Likely*, *Uncertain*, *Don't know*),
   calibrated on the examples; never a percentage.
4. **Orientation.** The option "Images with no right side up" averages the embeddings of the 4 rotations or the 8
   symmetries, for textures, parts and microscopy.

The artefact is the head (`head.npz`) over the cached embeddings; the measure is on the reference labels, which
are never used to learn.

## Variants

| Variant | Network | Default on |
|---|---|---|
| `vits14` | DINOv2 ViT-S/14 | CPU |
| `vitb14` | DINOv2 ViT-B/14 | GPU |

## Sources and licence

- DINOv2: Oquab et al., 2023; code and weights Apache-2.0, <https://github.com/facebookresearch/dinov2>
  (weights through timm, pinned commit and SHA-256).
- This family: Apache-2.0.

## Limits

- The network is frozen, so what the embeddings do not separate cannot be learnt; for that, use a fine-tuning
  family (`cls-finetune-dinov2`, `cls-finetune-timm`).
- At least two classes with two examples each are needed to learn.
