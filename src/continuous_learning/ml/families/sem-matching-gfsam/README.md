# sem-matching-gfsam

Regions from SAM points, in the style of GF-SAM (training-free few-shot segmentation): DINOv2 matches the patches
of a new image with those of a few of your masks, a graph over the matches picks the point prompts, and SAM 2.1
cuts the region from them. Nothing is trained. It uses the SAM 2.1 and DINOv2 components and their downloads,
nothing of its own. The worker (`workers/sam_matching_regions.py`) is shared with the other region families that
prompt SAM from DINOv2 matches; the method is in `workers/_gfsam.py`.

## Method

1. **Shots.** Each class shows `shots` support images with its mask: the one with the largest region first, then
   the most unlike (as `sem-matching-seggpt`, shared in `workers/_shots.py`). Their DINOv2 patch tokens (before
   the last norm, at 518 px: 37 x 37 patches) and the share of each patch their mask covers are the artefact,
   `weights/prompts.npz`.
2. **Priors.** Each patch of a new image gets its most and its mean cosine similarity to the patches inside the
   masks of the shots, and the same outside them.
3. **Points.** The positive maps are multiplied and scaled to 0 to 1, cleared where the outside map is higher,
   and as many of the best patches as the map sums to (at most `max_points`) become point prompts.
4. **Masks and graph.** SAM 2.1 decodes one mask per point. A mask that covers another point links the two
   points; the connected groups are the clusters.
5. **Growth and consistency.** In each cluster the masks, best first, join while they add mostly positive
   patches; a point stays when its own cluster is the closest by the self-similarity of the image. The union of
   the masks that pass both is the region (the best cluster's mask when none does).
6. **Output.** `regions/<image id>.npz` on a 256 x 256 grid of the squashed image: `0.5 + 0.5 * score` inside the
   region, where the score is the mean similarity to the shots of the masks that cover the pixel, and below 0.5
   outside it, so the threshold of every class is 0.5. Each class is found on its own, so the time per image
   grows with the number of classes.
7. **Levels.** Each support image marked complete or with a class marked absent is also scored with shots
   chosen as if it were not in the support (`support.regions/`); the core calibrates *Likely* on these and on the
   validation images. A class that only this image shows scores 0 on it.

It is an own port of the method, not the code of the authors: the masks are kept on a 256 x 256 grid instead of
1024 px, a point prompt is at the centre of its patch, and SAM 2.1 and the DINOv2 ViT-B/14 of the components
replace SAM ViT-H and DINOv2 ViT-L. Its results are not those the paper reports.

## Variants

| Variant | SAM 2.1 | DINOv2 | Default |
|---|---|---|---|
| `small-vitb14` | Hiera-S | ViT-B/14 | Apple GPU |
| `large-vitb14` | Hiera-L | ViT-B/14 | CUDA GPU |

No variant runs on the CPU: without a GPU the family is listed with "Requires a GPU" and the server refuses it.

## Sources and licence

- Method: Zhang et al., "Bridge the Points: Graph-based Few-shot Segment Anything Semantically", NeurIPS 2024;
  https://github.com/ANDYZAQ/GF-SAM at commit `f227d1d856c6cd33b420b18411e28369365bec02`, MIT (its notice is kept
  in `workers/_gfsam.py`).
- SAM 2.1 and DINOv2: code and weights Apache-2.0, ungated.
- This family: MIT code, Apache-2.0 weights.

## Limits

- A coarse pre-annotation: SAM cuts objects, so an amorphous region that SAM does not see as one thing is cut in
  pieces or missed.
- The score is a similarity, not a calibrated probability.
- No ONNX export.
