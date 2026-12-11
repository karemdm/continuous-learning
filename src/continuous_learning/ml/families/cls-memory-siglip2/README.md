# cls-memory-siglip2

Classification by examples, without training the network: the image tower of SigLIP 2 describes each image with
numbers (embeddings) and a light head fitted on the examples a person labelled answers for the other images.
The same learning as `cls-memory-dinov2` with another backbone.

## Method

1. **Embeddings.** The component `siglip2` (ViT-B/16, pooled by its attention head) embeds every image once; the
   vectors are cached in their own cache, apart from those of the other backbones.
2. **Head and levels.** Shared with the other memory families: `prototype`, `ridge` or `knn` (`auto` by
   leave-one-out), levels in words, the option "Images with no right side up", the measure on the reference
   labels and the card.
3. **Near-duplicate groups.** SigLIP 2 vectors are very close to each other, so this family does not make
   groups of its own (`near_duplicates` is false in its component file); the groups of the project stay those of
   the DINOv2 embeddings, or one per image when there are none.

## Variants

| Variant | Network | Default on |
|---|---|---|
| `vitb16` | SigLIP 2 ViT-B/16 (`timm/vit_base_patch16_siglip_224.v2_webli`) | every device |

## Sources and licence

- SigLIP 2: Tschannen et al., 2025; code and weights Apache-2.0,
  <https://huggingface.co/timm/vit_base_patch16_siglip_224.v2_webli> (pinned commit and SHA-256).
- This family: Apache-2.0.

## Limits

- Heavier per image than the other memory families, so slow on a CPU; the vectors are computed once per image.
- Trained to match images with text, it sees different things from DINOv2; which one suits a dataset is measured
  by learning with each and comparing the versions.
