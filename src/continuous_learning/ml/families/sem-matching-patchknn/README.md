# sem-matching-patchknn

Regions by neighbours: each patch of the image takes the class of the most similar labelled patches of your masks.
Nothing is trained, neither the network nor a head. It uses the same DINOv2 patch grid (and the same patch cache) as
`sem-memory-dense`, so the two can be compared on the same images.

## Method

1. **Patches.** As in `sem-memory-dense`: every image is squashed to `resolution` pixels and the frozen DINOv2 gives
   its grid of patch tokens.
2. **Patch labels.** The masks and polygons of the images marked complete give each patch the class that covers at
   least `patch_label_threshold` of it (the background otherwise); a more mixed patch is left out.
3. **Bank.** The labelled patches are L2-normalised and kept in `weights/bank.npz`. When there are more than
   `bank_size` (or than the memory ceiling allows), a stratified sample stays: every label gets the same room, a
   small class keeps all its patches. The sample is deterministic for a seed.
4. **Vote.** The `k` most similar bank patches (cosine similarity) vote for their label, closer ones counting more;
   each label weighs by the inverse of its share of the patches, so a small class is not drowned by the
   background. The votes are the probability of each class.
5. **Threshold per class.** On the support only: the images are split in three folds, a bank built without each fold
   votes for it, and each class keeps the threshold with the best patch IoU; the probabilities are remapped so that
   it falls at 0.5, the default `region_threshold`. The reference images are never used.
6. **Output.** `regions/<image id>.npz`, as in `sem-memory-dense`; with `refine_edges` the probabilities are fitted
   to the edges of the image.
7. **Levels.** Each support image marked complete or with a class marked absent is also scored by the bank without
   its own patches (they do not vote), in `support.regions/<image id>.npz`; the core calibrates *Likely* on these
   and on the validation images. The weights of the labels, the sample of the bank and the thresholds stay those of
   the whole support; a class that only this image shows scores 0 on it.
8. **Continual learning.** Every new mask joins the bank on the next learning. With `keep_patches` on, the patch
   grids are kept so only the bank is built again.

## Variants

| Variant | DINOv2 | Default |
|---|---|---|
| `vits14` | ViT-S/14 | CPU |
| `vitb14` | ViT-B/14 | GPU |

## Sources and licence

- Method: k-nearest-neighbour classification of frozen self-supervised patch tokens, as in the dense k-NN
  evaluation of DINOv2 (Oquab et al., 2023). Own implementation.
- DINOv2: code and weights Apache-2.0, <https://github.com/facebookresearch/dinov2>.
- This family: Apache-2.0.

## Limits

- A coarse pre-annotation: the patch is 14 pixels of the squashed image (see `sem-memory-dense`).
- One class per pixel.
- The bank is held in memory to predict; a very large bank is sampled down.
- No ONNX export.
