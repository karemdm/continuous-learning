# sem-matching-frost

Regions by a density ratio: each class is compared with the rest through the labelled patches of your masks, with
no training of the network and no head. It uses the DINOv3 patch grid (and the patch cache) of `sem-matching-insid3`,
so the two can be compared on the same images.

It is an own, simpler version of the FROST method (Park, Apache-2.0): no flip augmentation of the support and no
candidate gate, and 448 or 672 px instead of the 1024 px of the paper. It is not the result of the paper.

## Method

1. **Patches and labels.** As in `sem-memory-dense`: the frozen DINOv3 gives a grid of patch tokens (16 pixels a
   patch); the masks of the images marked complete give each patch the class that covers at least
   `patch_label_threshold` of it.
2. **Support.** The labelled patches are kept in `weights/support.npz`; above `anchor_size` a sample stays, the same
   room for every label.
3. **Debias and whiten.** Tokens go on the unit sphere, the directions that only carry position (found on a black
   image) are projected out, and a within-class covariance, pulled towards an identity, whitens them.
4. **Density ratio.** A von Mises-Fisher kernel density of the class and of the rest; the bandwidth has the best
   leave-one-out margin on the support. A patch scores the log of the ratio: above zero it is the class.
5. **Smoothing.** The ratio is smoothed over the grid with a graph of patches that couples tokens, colours, distance
   and score; a logistic turns it into the probability of the class, 0.5 at the boundary.
6. **Output.** `regions/<image id>.npz`, as in `sem-memory-dense`.
7. **Levels.** Each support image marked complete or with a class marked absent is also scored with its own anchors
   out of both densities, in `support.regions/<image id>.npz`; the core calibrates *Likely* on these and on the
   validation images. The sample of the support, the whitener and the bandwidth stay those of the whole support; a
   class that only this image shows scores 0 on it.

## Variants

| Variant | DINOv3 | Default |
|---|---|---|
| `vits16` | ViT-S/16, 22 M parameters | CPU |
| `vitl16` | ViT-L/16, 303 M parameters | GPU |

- **Licence**: Apache-2.0 code; DINOv3 weights under the DINOv3 License (custom, `dinov3-license`), ungated timm copies.
- It is the recommended family for regions on CPU and on an Apple GPU (ViT-S/16), and `sem-matching-seggpt` on CUDA; compare them with `sem-memory-dense` and `sem-matching-patchknn` on your own images.

Worker: `ml/workers/frost_regions.py` (statistics in `_frost.py`). Sources: https://github.com/jhpark-ai/FROST,
https://huggingface.co/timm/vit_large_patch16_dinov3.lvd1689m.
