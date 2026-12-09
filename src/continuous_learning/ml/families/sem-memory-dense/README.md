# sem-memory-dense

Regions by example: the class of each pixel learned from a few masks, without training the network. DINOv2 describes
every patch of the image and a small head, fitted on the patches of the masks, gives each patch a probability per
class. Recommended for amorphous regions (stains, corrosion, opacities) and as the first family of a segmentation
project.

## Method

1. **Patches.** Every image is squashed to `resolution` pixels (448 by default, 672 for small findings) and DINOv2
   gives its grid of patch tokens: 32 x 32 at 448, 48 x 48 at 672. The network is frozen.
2. **Patch labels.** The polygons and masks of each image marked complete are painted into one class per pixel
   (the later object wins where two overlap; the rest of the image is background) and pooled into the patch grid.
   A patch learns the class that covers at least `patch_label_threshold` of it (0.5 by default); a more mixed
   patch is left out of the training.
3. **Head.** `head` is a logistic regression (default) or a one-layer MLP over the background and the classes, on
   the standardised tokens, fitted in NumPy. Each class weighs by the inverse of its share of the patches, so a
   small region is not drowned by the background.
4. **Threshold per class.** On the support only: the images are split in three folds, a head fitted without each
   fold scores it, and each class keeps the threshold with the best patch IoU. The probabilities are remapped so
   that this threshold falls at 0.5, the default `region_threshold`. The reference images are never used.
5. **Output.** `regions/<image id>.npz`: the probability of each class on the patch grid; the application
   stretches it to the image with bilinear interpolation. With `refine_edges`, the probabilities are first
   stretched to a grid four times finer and fitted to the edges of the image with a guided filter on its grey
   levels.
6. **Continual learning.** Every new mask joins the patches and the head is fitted again. With `keep_patches` on,
   the patch grid of every image is kept in half precision, so the next learning reads it instead of running the
   network again; the kept grids stay under a disk ceiling, the least recently used going first, the images of
   the support staying.

The artefact is `weights/head.npz` (classes, input size, standardisation, layers and the threshold of each class).

**Export.** Models > Versions, "Export to ONNX", writes the DINOv2 backbone and the head of a version as one ONNX graph
(opset 17), `model.onnx`, with `model.json` next to it. The input `image` is float32 `(N, 3, size, size)`: the image
squashed to `resolution` pixels with the resize filter, the mean and the std of DINOv2. The output `probs` is float32
`(N, classes, h, w)`: the probability of each class on the patch grid, the background left out, computed as the
application does (the patch tokens rounded to half precision, the standardisation, the layers, the softmax and the
remap that moves the threshold of each class to 0.5). The planes are then stretched to the image with bilinear
interpolation (pixel centres aligned), and a pixel takes the class of the highest probability among the classes at or
above `region_threshold`; `model.json` holds the classes in the order of the planes, the preprocessing, these steps and
the card. The edge refinement of `refine_edges` is not in the graph. When ONNX Runtime is installed, the file is run
once on random inputs and compared with the probabilities of the application.
The card also measures, for context, a trivial baseline on the same reference images: the position prior, where
each class usually is in the support images, whatever the image shows.

## Variants

| Variant | DINOv2 | Default |
|---|---|---|
| `vits14` | ViT-S/14 | CPU |
| `vitb14` | ViT-B/14 | GPU |

## Sources and licence

- Method: a linear probe on frozen self-supervised patch tokens, as in the dense evaluation of DINOv2 (Oquab et
  al., 2023) and DINOv3 (Siméoni et al., 2025; 47.0 mIoU on ADE20k with a linear head on ViT-S/16, as reported).
  Own implementation.
- DINOv2: code and weights Apache-2.0, <https://github.com/facebookresearch/dinov2>.
- This family: Apache-2.0.

## Limits

- A coarse pre-annotation: the patch is 14 pixels of the squashed image, so thin structures and small findings
  need 672, `refine_edges` or the brush.
- One class per pixel: touching objects of a class become one region (use a family of separate objects to count
  them).
- The ONNX export gives the patch grid: the edge refinement of `refine_edges` stays in the application.
