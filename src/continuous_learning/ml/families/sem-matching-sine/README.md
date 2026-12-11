# sem-matching-sine

Regions by example on DINOv2: SINE (Liu et al., NeurIPS 2024) reads your example images with their masks and
draws the regions of the same class on a new image, with a matching transformer the authors trained on a frozen
DINOv2. Nothing is trained and no head is fitted. Research only. It needs a CUDA GPU.

## Method

1. **Prompts.** For every class, `shots` support images that have the class (1 to 5): the one with the largest
   region first, then the one most unlike the ones already chosen (`_shots.py`, as for SegGPT). They are
   squashed to 518 x 518 and kept, with their masks, in `weights/prompts.npz`.
2. **Features.** Every image is normalised, padded with zeros to 896 x 896 at the bottom and the right, as SINE
   does, and encoded by DINOv2 ViT-L/14 (the patch tokens before the last norm) and a small neck to 256 channels.
   The features of an example are computed once and kept for the next images.
3. **Matching.** The features of the examples of a class are pooled inside their masks into queries; the
   matching transformer of SINE reads them with the features of the new image and decodes 200 masks, each with
   a probability of the class. One class at a time, as SINE's few-shot evaluation does.
4. **Output.** The probability of a pixel is the sum of the masks weighted by their probability of the class,
   clipped to 1, in `regions/<image id>.npz` on a 259 x 259 grid, which the core stretches to the image; a class
   without a prompt has probability 0. A pixel is of the class from 0.7 (`region_threshold`), the threshold of
   SINE's evaluation.
5. **Levels.** From the scores on the validation images and on the support images marked complete or with a
   class marked absent: each is painted, in `support.regions/<image id>.npz`, with the prompts chosen as if it
   were not in the support.

The inference follows the SINE code at commit `5fb537fd576906e340560aaaf3675da3e98f1181` (`inference_fss`): the
encoder is the DINOv2 of `timm`, and `ml/workers/_sine.py` ports the neck and the matching transformer. On
random weights and the same features it gives the same logits and masks as the original code (largest
difference of the probability below 1e-4). As in the original, the attention mask of the first prediction is
used by every layer of the decoder.

## Variant

| Variant | Network | Weights | Default |
|---|---|---|---|
| `vit-large` | DINOv2 ViT-L/14 + the SINE matching transformer (323 M parameters) | `pytorch_model.bin` of the authors on Google Drive (1.3 GB), pinned by size and SHA-256 | CUDA |

- **Licence (research only)**: the code is BSD-2-Clause, but the README of SINE limits its use to academic use
  (commercial use needs the authors), and the arXiv listing of the paper is CC BY-NC-ND 4.0. Both texts are
  recorded here and shown before the download. Not gated.
- **Download**: one fixed address on Google Drive, with no login and no licence to accept; the confirm step of
  Drive is its notice for large files. If Drive answers with a web page (a download limit or the notice)
  instead of the file, the download stops with `weights_host_refused`; a wrong file fails the SHA-256. Nothing is
  kept in either case.
- **Extra**: `ml` (`torch`, `timm`); no code is run from the checkpoint (`weights_only` loading).
- **Devices**: CUDA only. The ViT-L at 896 px is too slow for a CPU; Apple GPUs are not offered because they were
  not tested.
- **Limits**: semantic regions only (SINE can also give separate objects, which would be another family); the
  518 px input limits fine detail; each class is decoded on its own, so the time per image grows with the
  classes.
- **Measured**: on Penn-Fudan pedestrians (natural images, research use) mIoU 0.749 with 1 labelled image and
  0.762 with 20, a little below SANSA and SegGPT; on synthetic textured images 0.138, far below them. Details in
  docs/models/segmentation.md.

Worker: `ml/workers/sine_regions.py` (network in `_sine.py`, the shared steps in `_example_regions.py`).
Sources: https://github.com/aim-uofa/SINE, https://arxiv.org/abs/2410.04842.
