# sem-matching-insid3

Regions by prototypes, in the style of INSID3 (training-free in-context segmentation on frozen DINOv3): the class
of each patch of a new image is the class of the closest prototype, the mean patch of each class in your masks.
Nothing is trained, neither the network nor a head. Experimental: it shares the patch grid, the patch cache and
the output with `sem-memory-dense`, so the two can be compared on the same images.

## Method

1. **Patches.** Every image is squashed to `resolution` pixels (448 by default, 672 for small findings) and the
   frozen DINOv3 gives its grid of patch tokens: 28 x 28 at 448, 42 x 42 at 672 (16 pixels a patch).
2. **Patch labels.** The masks and polygons of the images marked complete give each patch the class that covers at
   least `patch_label_threshold` of it (the background otherwise); a more mixed patch is left out.
3. **Prototypes.** The mean token of the support is removed from every token, then each label (the background and
   each class) keeps the mean of its patches. Each patch of a new image takes a softmax over its distances to the
   prototypes. No weight is fitted.
4. **Threshold per class.** On the support only, as in `sem-memory-dense`: prototypes built without each fold
   score it and each class keeps the threshold with the best patch IoU. The reference images are never used.
5. **Output.** `regions/<image id>.npz`, as in `sem-memory-dense`; with `refine_edges` the probabilities are fitted
   to the edges of the image.
6. **Levels.** Each support image marked complete or with a class marked absent is also scored with the mean token
   and the prototypes of the other images (built again from the sums of the support, so exactly those), in
   `support.regions/<image id>.npz`; the core calibrates *Likely* on these and on the validation images. The
   thresholds stay those of the whole support; a class that only this image shows scores 0 on it.
7. **Continual learning.** Every new mask joins the prototypes on the next learning. With `keep_patches` on, the
   patch grids are kept so only the prototypes are built again.

The artefact is `weights/head.npz`: the standardisation, the prototypes as the layers of a linear head and the
threshold of each class.

## Variants

| Variant | DINOv3 | Default |
|---|---|---|
| `vits16` | ViT-S/16 | every device |

## Sources and licence

- Idea: training-free in-context segmentation on frozen DINOv3 features (INSID3). This family is an own, simpler
  implementation (class prototypes on the patch tokens); it does not reproduce the method of the paper step by
  step, so its results are not those the paper reports.
- Code: Apache-2.0. DINOv3 weights: the ungated copy published by timm on the Hugging Face hub
  (`timm/vit_small_patch16_dinov3.lvd1689m`), under the DINOv3 License (custom), recorded as `dinov3-license` in
  the card of every version. The weights are downloaded once, with consent, and stay on the computer.

## Limits

- A coarse pre-annotation: the patch is 16 pixels of the squashed image.
- One class per pixel.
- Slow on CPU compared with a convolutional network; never the recommended family.
- No ONNX export yet.
