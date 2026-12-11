# sem-matching-sansa

Regions by example on SAM 2: SANSA (Cuttano et al., NeurIPS 2025) reads your example images with their masks as
the earlier frames of a video and follows the same kind of region on a new image. Small adapters, already trained
by the authors, make the frozen SAM 2 follow the meaning of a region and not only one object. Nothing is trained
and no head is fitted. It needs a CUDA GPU.

## Method

1. **Prompts.** For every class, `shots` support images that have the class (1 to 5): the one with the largest
   region first, then the one most unlike the ones already chosen (a small grey thumbnail tells images apart).
   They are squashed to 640 x 640 and kept, with their masks, in `weights/prompts.npz`.
2. **Memory.** Each example image goes through the image encoder of SAM 2 Large with the SANSA adapters (the
   last two stages of Hiera) and is written into the memory of SAM 2 with its mask, as a frame whose mask is
   given. An example is encoded once and its memory kept for the next images.
3. **New image.** The new image is the next frame: its features read the memory of the examples of a class and
   the mask decoder of SAM 2 gives the region (the best of its three masks). The image is encoded once for all
   classes; a class costs only the memory attention and the decoder.
4. **Output.** `regions/<image id>.npz` with the sigmoid of the mask logits of each class on a 160 x 160 grid,
   which the core stretches to the image; a class without a prompt has probability 0. Two classes are painted
   independently, so where they overlap the core keeps the higher one.
5. **Levels.** From the scores on the validation images and on the support images marked complete or with a
   class marked absent: each is painted, in `support.regions/<image id>.npz`, with the prompts chosen as if it
   were not in the support.

The inference follows the SANSA code at commit `f562b5642940e08a57e3da2608b804b99af3763b` (mask prompts): the
SAM 2 network comes from the `sam2` package, and `ml/workers/_sansa.py` adds the adapters and the memory read of
SANSA. On random weights it gives the same mask logits as the original code (largest difference below 1e-4).

## Variant

| Variant | Network | Weights | Default |
|---|---|---|---|
| `large-universal` | SAM 2 Hiera-L (224 M parameters) with the universal SANSA adapters | `facebook/sam2-hiera-large` (`sam2_hiera_large.pt`, 0.9 GB, Apache-2.0) and the release asset `sansa_universal.pth` of the SANSA repository (105 MB, MIT), each pinned by SHA-256 | CUDA |

- **Licence**: MIT code and adapters, Apache-2.0 SAM 2; not gated, not research only.
- **Why SAM 2 and not SAM 2.1**: the adapters were trained on the SAM 2 Large of July 2024; the family loads that
  checkpoint, not the SAM 2.1 one of the `sam21` component.
- **Extra**: `sam` (`torch`, `sam2`); no code is run from the checkpoints.
- **Devices**: CUDA only. The authors trained adapters for SAM 2 Large only, which is too slow for a CPU; Apple
  GPUs are not offered because they were not tested.
- **Limits**: one checkpoint (the universal model); the 640 px input limits fine detail; with more than one
  example the memory of SAM 2 holds at most 7 frames, so 5 examples are the most.
- **Measured**: on synthetic textured images only (two classes told apart by texture, 10 images labelled),
  mIoU 0.661 with one example per class and 0.532 with five, against 0.504 and 0.696 for SegGPT with one and
  four; valid between families, not as a number for natural images. On Penn-Fudan pedestrians (natural
  images, research use) 0.795 with 1 labelled image and 0.807 with 20, the best of the families by example
  up to 5 images. Details in docs/models/segmentation.md.

Worker: `ml/workers/sansa_regions.py` (network in `_sansa.py`, the shared steps in `_example_regions.py`).
Sources: https://github.com/ClaudiaCuttano/SANSA, https://arxiv.org/abs/2505.21795,
https://huggingface.co/facebook/sam2-hiera-large.
