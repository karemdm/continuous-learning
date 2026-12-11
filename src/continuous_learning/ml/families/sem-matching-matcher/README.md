# sem-matching-matcher

Regions from matched pairs with SAM, in the style of Matcher (one-shot segmentation with all-purpose feature
matching): DINOv2 matches the patches of a few of your masks one to one with those of a new image, both ways, the
matched patches become sets of point prompts, and SAM 2.1 cuts a mask from each set; the masks closest to the
examples are joined. Nothing is trained. It uses the SAM 2.1 and DINOv2 components and their downloads, nothing of
its own. The worker (`workers/sam_matching_regions.py`) is shared with `sem-matching-gfsam`; the method is in
`workers/_matcher.py`.

**Research only.** The code of the method is under the 2-clause BSD licence for academic use; the authors ask
commercial users to contact them. The family is marked research only: the model picker shows it with its
licence before a run starts.

## Method

1. **Shots.** Each class shows `shots` support images with its mask (default 1, as the paper): the one with the
   largest region first, then the most unlike (`workers/_shots.py`). Their DINOv2 patch tokens (before the last
   norm, at 518 px: 37 x 37 patches) and the share of each patch their mask covers are the artefact,
   `weights/prompts.npz`.
2. **Matching.** The patches inside the masks of the shots are assigned one to one to the patches of the new
   image at the greatest total cosine similarity (Hungarian); the matched patches are assigned back to all the
   patches of the shots, and a match stays when it comes back inside a mask. Of more than 40 matches the better
   half stays.
3. **Prompts.** The matched patches are grouped into 8 centres (k-means++), and every set of 4 to 6 centres is a
   prompt of positive points; SAM 2.1 decodes one mask per prompt.
4. **Scores and merge.** A mask scores 1 minus the earth mover's distance between the patches inside the masks of
   the shots and the patches under the mask. Of the `merge` best masks, those whose score is above
   `merge_threshold` times the best are joined into the region.
5. **Output.** `regions/<image id>.npz` on a 256 x 256 grid of the squashed image: `0.5 + 0.5 * score` inside the
   region, where the score is that of the best mask that covers the pixel, and below 0.5 outside it, so the
   threshold of every class is 0.5. Each class is found on its own, so the time per image grows with the number
   of classes. The centres and the prompts are drawn from a generator seeded by the seed, the class and the
   image, so an image gets the same region every time.
6. **Levels.** Each support image marked complete or with a class marked absent is also scored with shots
   chosen as if it were not in the support (`support.regions/`); the core calibrates *Likely* on these and on the
   validation images.

It is an own port of the method, not the code of the authors: the earth mover's distance is the entropic
(Sinkhorn) approximation on at most 256 patches of each side, the masks are kept on a 256 x 256 grid, a point
prompt is at the centre of its patch, the instance output is not used, and SAM 2.1 and the DINOv2 ViT-B/14 of the
components replace SAM ViT-H and DINOv2 ViT-L. Its results are not those the paper reports.

## Variants

| Variant | SAM 2.1 | DINOv2 | Default |
|---|---|---|---|
| `small-vitb14` | Hiera-S | ViT-B/14 | Apple GPU |
| `large-vitb14` | Hiera-L | ViT-B/14 | CUDA GPU |

No variant runs on the CPU: without a GPU the family is listed with "Requires a GPU" and the server refuses it.

## Sources and licence

- Method: Liu et al., "Matcher: Segment Anything with One Shot Using All-Purpose Feature Matching", ICLR 2024;
  https://github.com/aim-uofa/Matcher at commit `d59b6c761f427d52b1ba00132a6b3488f169d039`, 2-clause BSD for
  academic use (its notice is kept in `workers/_matcher.py`).
- SAM 2.1 and DINOv2: code and weights Apache-2.0, ungated.
- This family: research only.

## Limits

- A coarse pre-annotation: SAM cuts objects, so an amorphous region that SAM does not see as one thing is cut in
  pieces or missed.
- The score is a distance between sets of patches, not a calibrated probability.
- With more shots the matching grows with the patches inside all their masks, and the regions are not always
  better: the one-to-one matching then also pairs more patches outside the object. One shot is the default.
- No ONNX export.
