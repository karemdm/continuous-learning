# det-matching-owlv2

Detection by example, without training: OWLv2 proposes one box per patch of each image and compares the class
embedding of each box with the boxes a person drew. Image queries only, never text. Experimental: OWLv2 was
trained on common objects, so abstract classes (a defect, a texture, a region of a chart) are found poorly.

## Method

1. **Patches.** The image is padded at the bottom and right to a square in grey, resized to the input side
   (960 px for B/16, 1008 px for L/14) and passed once through OWLv2. Every patch gives a box, an objectness
   (how likely it holds an object, whatever the class) and a class embedding, L2-normalised. The text tower
   never runs.
2. **Regions.** The 300 patches of highest objectness are the regions of the image. They do not depend on the
   examples, so they are cached per variant and input size: adding boxes only scores them again.
3. **Exemplars.** Every support box becomes the class embedding of the patch whose box overlaps it best (of the
   patches within 80% of the best IoU, the one with the highest objectness), as OWLv2 picks the query of an
   image. The exemplar set grows with every box; nothing is trained.
4. **Matching.** From here the family is `det-matching-ntt`: negatives from the images marked complete (the
   doubtful ones left out), the score of a region (the mean of its `top_k_exemplars` best cosine similarities to
   the exemplars of its best class against the same for the negatives, through a softmax: 0 to 1), the tuning
   of `score_threshold` and `nms_iou` at `auto` on the support, one image left out at a time, and the support
   boxes scored without their own image for the *Likely* level. The reference images are never used.

The artefact is `weights/references.json` (classes, counts, tuned values, regions per image and
`top_k_exemplars`) and `weights/references.npz` (exemplar and negative embeddings).

## Variants

| Variant | Weights | Input | Default |
|---|---|---|---|
| `base` | `google/owlv2-base-patch16-ensemble`, pinned | 960 px (60 x 60 patches) | every device |
| `large` | `google/owlv2-large-patch14-ensemble`, pinned | 1008 px (72 x 72 patches) | |

The `-finetuned` checkpoints are not offered: they are published only as pickled PyTorch files.

## Comparison

Compare a version of this family with one of `det-matching-ntt` in the Compare panel of Models: both are
measured on the same reference images of the type, with the number of boxes and the interval of each figure.
The family stays experimental until that comparison is made on a project.

## Sources and licence

- Method: Minderer et al., "Scaling Open-Vocabulary Object Detection", 2023 (OWLv2), and "Simple
  Open-Vocabulary Object Detection with Vision Transformers", 2022 (image-conditioned queries).
- Code: Apache-2.0, <https://github.com/google-research/scenic/tree/main/scenic/projects/owl_vit> (code and
  checkpoints) and the `Owlv2ForObjectDetection` of `transformers`.
- Weights: Apache-2.0, not gated, <https://huggingface.co/google/owlv2-base-patch16-ensemble>.
- This family: Apache-2.0.

## Limits

- Weak on abstract classes and on objects unlike the detection datasets OWLv2 was trained on.
- One box per patch: an object smaller than a patch, or many objects in one patch, can be missed.
- Heavy per image (a ViT at about 1000 px): recommended on a GPU; on a CPU only as a background job.
- No ONNX export: a version is its references, not a network.

Worker: `ml/workers/det_owl.py` (the matching of `ml/workers/det_matching.py`), network in
`ml/workers/_owl.py` (extra `owl`).
