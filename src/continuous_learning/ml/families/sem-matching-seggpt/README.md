# sem-matching-seggpt

Regions in context: SegGPT (BAAI) gets a few of your images with their masks as the prompt and paints the same
region on the other images. Nothing is trained and no head is fitted.

## Method

1. **Prompts.** For every class, `shots` support images that have the class: the one with the largest region first,
   then the one most unlike the ones already chosen (a small grey thumbnail tells images apart). They are squashed to
   448 x 448 and kept, with their masks, in `weights/prompts.npz`.
2. **Painting.** The prompt image and the new image are stacked into one canvas; the network fills in the half of the
   new image. The mask of the class is painted white on black, so how white the network painted a pixel is the
   probability of the class. One pass per class and shot; with several shots the features are ensembled inside the
   network (`ensemble: feature`) or the masks are averaged (`ensemble: mask`).
3. **Output.** `regions/<image id>.npz` with the probability of each class on a 224 x 224 grid, which the core
   stretches to the image; a class without a prompt has probability 0.
4. **Levels.** From the scores on the validation images and on the support images marked complete or with a class
   marked absent: each is painted, in `support.regions/<image id>.npz`, with the prompts chosen as if it were not in
   the support (the same prompts unless it is one of them), so a class that only this image shows scores 0 on it.

## Variant

| Variant | Network | Weights | Default |
|---|---|---|---|
| `vit-large` | SegGPT ViT-L/16, 371 M parameters | `BAAI/seggpt-vit-large`, 1.5 GB, pinned by commit and SHA-256 | every device |

- **Licence**: MIT code, Apache-2.0 weights; not gated. It is the recommended family for regions on a CUDA GPU; compare it with `sem-matching-patchknn` on your own images.
- **Extra**: `seggpt` (`transformers`); no code is run from the checkpoint.
- **Limits**: fine detail is limited at 448 px, thin structures are weak, and a class costs one pass per shot and image.

Worker: `ml/workers/seggpt_regions.py` (helpers in `_seggpt.py`). Sources: https://github.com/baaivision/Painter,
https://huggingface.co/BAAI/seggpt-vit-large.
