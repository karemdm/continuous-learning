# ano-anomalydino

Anomaly detection from Normal images alone, without training: DINOv2 describes every image as a grid of patch
tokens, the patches of the Normal images form a bank, and a patch of a new image that is far from every patch of
the bank is abnormal. Own implementation of AnomalyDINO (Damm et al., WACV 2025), not their code.

## Method

1. **Bank.** `fit` runs DINOv2 on every Normal image at the chosen size and keeps its L2-normalised patch tokens
   in `bank.npz`. Nothing is trained and no weights are downloaded beyond the DINOv2 component the
   classification families already use.
2. **Patch score.** The cosine distance of a patch to its `k` nearest patches of the bank (averaged; `k = 1` as in
   the paper). The result is a score map on the patch grid.
3. **Image score.** The mean of the top 1% patch scores among the patches the foreground mask keeps.
4. **Foreground mask.** The first principal component of the patch tokens of an image, signed so that the border
   is background, dilated by one patch. With `auto` it is used only when the Normal images show an object in the
   middle; on a texture the whole image counts.
5. **Threshold.** Each Normal image is also scored against the bank without itself and without its near-duplicate
   group (leave one out); the core picks the threshold and the levels in words from those scores.

The artefact is `bank.npz`, the score maps (`anomaly/<image id>.npy`) and the global embedding of every image,
which the core uses to order the images.

## Variants

| Variant | Network | Default on |
|---|---|---|
| `vits14` | DINOv2 ViT-S/14 | every device |
| `vitb14` | DINOv2 ViT-B/14 | |

Parameters: `resolution` (224, 448 or 672), `foreground_mask` (`auto`, `on`, `off`) and `k`.

## Sources and licence

- Method: Damm et al., "AnomalyDINO: Boosting Patch-based Few-shot Anomaly Detection with DINOv2", WACV 2025,
  <https://github.com/dammsimon/AnomalyDINO> (Apache-2.0).
- DINOv2: code and weights Apache-2.0, <https://github.com/facebookresearch/dinov2>.
- This family: Apache-2.0.

## Limits

- It knows only what the Normal images show: a normal variation they do not cover is scored as an anomaly.
- A larger size finds smaller defects and takes longer; the bank grows with the Normal images and the size.
- The score says how unlike the Normal images a region is, not what kind of defect it is.
