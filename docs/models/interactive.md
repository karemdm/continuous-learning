# Interactive segmentation

Click or box to mask, while labelling. It is a tool, not an annotation type: it creates labels (`human` objects, because the
person accepts each mask), never model versions, so it has no verdict.

The image encoder runs once per image and its embedding is cached (`cache/sam/`, key = image id + family + variant);
each click or box runs only the prompt encoder and mask decoder (light enough for a CPU [Estimate]). The `decode` step
runs in a warm worker in `serve` mode while the annotation view is open.

## Click-to-segment (`int-sam21`)

- **Prepare** (`POST /api/projects/{id}/ml/sam/prepare`, body `{image_ids, component, device, consent}`): the image on screen
  first, then the next one. Each image says whether its embedding is cached; the missing ones are encoded by one
  `ml_sam_encode` job on the lane of the device (an encoding already queued or running for them is followed,
  never queued twice). The answer carries `encode_seconds`, the encoder time per image `bench` measured for the
  variant and device, or null before it was measured. The weights follow the consent rule above.
- **Decode** (`POST /api/projects/{id}/ml/sam/decode`, body `{image_id, points: [[x, y, label]], box, component,
  device, multimask}`, coordinates relative to the image, label 1 adds and 0 removes): the warm worker turns the prompts
  into candidates, smallest first, each a PNG mask at the size of the image with its share of the image and the
  IoU the network predicts (`iou_pred`, null when it gives none). `best` is the index of the highest `iou_pred`,
  null as soon as one is missing. Three candidates for one or two prompts, one after. Nothing is saved: a
  candidate is a suggestion until the person accepts it, and the screen saves it as a label of the person.
  An image not encoded yet is refused with `sam_not_prepared` (409); a decode that fails with
  `sam_decode_failed` (422).
- **Outline** (`POST /api/projects/{id}/ml/sam/outline`, body `{image_id, png}`, a candidate as a base64 PNG at the size
  of the image): traces the mask into polygons, one per part and largest first (specks left out, as for an accepted
  suggestion), each `{points, holes, outline, tolerance}` relative to the image: `points` and `holes` simplified
  by the size of the part without crossing (as for an accepted suggestion, docs/models/segmentation.md),
  `tolerance` the one used in pixels, and `outline` the rings along the edges of the pixels. The screen asks for it when the person accepts a candidate. Nothing is saved; a PNG that cannot be read is refused with `mask_invalid` (422).
- **Warm worker**: one per variant and device, started by the first decode (the network loads once) and kept
  with the last two embeddings in memory. It stops when the annotation view closes (`POST /api/ml/sam/close`),
  after 10 minutes without a click, and when the server stops; a worker that died is started again by the next
  click. It runs outside the job queue: a decode is light, the encoder stays a job on the device lane.
- **Networks** (`GET /api/ml/sam/engines`): the networks the tool can run (`sam21`, the default, `mobilesam` and `samhq`),
  each with the licence of its weights. `component` in the bodies above (and `?component=` in `GET /api/ml/sam`)
  picks one; embeddings are cached per component and variant, so switching never mixes them.
- **Screen**: the Click-to-segment tool (S) of Label uses these routes; markers, candidates and keys are in
  [docs/UX.md](../UX.md) 4.1. A switch in the option strip changes the network, with the licence of its weights as
  a chip next to its name; the image on screen is prepared again for the network chosen and the points stay.

## The SAM 2.1 component (`sam21`)

The network is the shared component `sam21` (kind `segmenter`, extra `sam`), pinned like the backbones: variants tiny,
small, base+ and large with the Hugging Face repository, the commit, the SHA-256 and the size of each checkpoint, all
Apache-2.0 (code and weights, licence file read). Input is squashed to 1024 x 1024 (mean and std of ImageNet).
The `sam` extra installs the official SAM 2 package from the Meta repository (`facebookresearch/sam2`, pinned to a
commit, with `hydra-core` and `iopath`), not the third-party `sam2` package of PyPI; it needs `git` at install time.

- **Weights**: only the pinned file of the catalogue is ever downloaded, and only after the person agrees. The request
  is refused with `weights_consent_required` (size, licence) until it says `consent: true`; a SHA-256 mismatch deletes
  the file. They are kept in `cache/weights/`. `GET /api/ml/sam` lists each variant with its size, licence, repository,
  whether it is downloaded and where, the embeddings it has cached, and whether the ML Python has the packages
  (otherwise `missing` lists the modules).
- **Encode** (job `ml_sam_encode`, queued by `POST /api/projects/{id}/ml/sam/prepare`): the encoder runs once per image and writes
  `cache/sam/sam21/<variant>/<image id>.<f16|f32>.npz` (the image embedding and the high-resolution features; half
  precision by default, about half the disk). A second run on the same images, variant and precision is all hits and
  runs nothing. A disk ceiling bounds the folder; the embeddings least recently used go first, never the job's own.
- **Decode** (worker operation): a point, a box or both on a cached embedding give one or three masks as PNG; no
  encoder runs.
- **Masks** (worker operation): automatic masks for the matching families, from a grid of `points_per_side` points
  (default 32), filtered by predicted IoU and stability and suppressed by mask IoU; the same embedding gives the same
  masks.
- **Devices**: tiny and small are the sizes for CPU, every size runs on GPU; the default is tiny on CPU and small on
  GPU. `bench` for the encoder is reported with the families that use the component.

## The MobileSAM component (`mobilesam`)

MobileSAM is SAM with a tiny ViT image encoder (9.66 M parameters in all) and the original prompt encoder and mask
decoder, so the encode step is lighter and the protocol is the one above. The component `mobilesam` (kind
`segmenter`, extra `mobilesam`) pins one variant, `vit_t`: the file `mobile_sam.pt` from the Hugging Face repository
`dhkim2810/MobileSAM` (card MIT; the same file ships in the Apache-2.0 code repository
[ChaoningZhang/MobileSAM](https://github.com/ChaoningZhang/MobileSAM)), with its commit, SHA-256 and size. The
licences are read and recorded as `verified`. The `mobilesam` extra installs the `mobile_sam` package from that
repository, pinned to a commit (needs `git` at install time). Input keeps the shape: the longest side goes to 1024
and the rest is padded; the embedding is one array (`image_embed`) cached in `cache/sam/mobilesam/vit_t/`.
`bench --family int-mobilesam` records the same measures as `int-sam21`, under its own key, so the two are
compared on the same images.

## The SAM-HQ component (`samhq`)

The network is the shared component `samhq` (kind `segmenter`, extra `samhq`): SAM with a high-quality output token
and a fusion of early encoder features, so the mask follows thin structures and fine edges better than plain SAM
(Ke et al., NeurIPS 2023). Variants: Light HQ-SAM (ViT-Tiny), ViT-B, ViT-L and ViT-H, pinned like the others to the
repository [lkeab/hq-sam](https://huggingface.co/lkeab/hq-sam) (commit, SHA-256 and size of each checkpoint). The
SAM-HQ code is Apache-2.0 and so is the licence of the weights on Hugging Face [Fact: repository and Hugging Face
metadata]; the repository is open, with no gate and no login. The checkpoints build on the SAM v1 weights
(Apache-2.0). The `samhq` extra installs the `segment-anything-hq` package from PyPI, whose metadata names the MIT
licence while the source repository carries Apache-2.0 [Fact]: both are permissive, and the licence chip shows
Apache-2.0 as in the repository.

It follows the contract of `sam21` (encode once, decode on the cached embedding, same warm worker, same consent rule
for the weights); the adapter is `workers/_samhq.py`, picked by `workers/sam.py`. Embeddings are cached in
`cache/sam/samhq/<variant>/` and hold the image embedding and the early encoder features the HQ decoder reads. The
longest side is resized to 1024 and the rest padded. The HQ decoder returns one mask per request (its best), so
there is no three-candidate choice. Light HQ-SAM (about 10 M parameters [Estimate]) is the default on CPU, ViT-B on
GPU. The `sam2.1_hq_hiera_large` checkpoint of the same repository needs the separate SAM 2 HQ code and is not
included. `bench --family int-samhq` records the same measures as `int-sam21`, under its own key.

## Families

| Family id | Network | Licence | Size | CPU / GPU | ONNX | Notes | Status |
|---|---|---|---|---|---|---|---|
| `int-sam21` | SAM 2.1 tiny, small, base+, large | Apache-2.0 code and weights [Fact] | tiny 38.9 M [Fact] | tiny, small / all | encoder and decoder separately; official OpenVINO notebook [Fact] | default; [card](../../src/continuous_learning/ml/families/int-sam21/README.md) | available |
| `int-samhq` | SAM-HQ Light (ViT-Tiny), ViT-B, ViT-L, ViT-H | Apache-2.0 code and weights [Fact] | Light HQ-SAM about 10 M [Estimate] | Tiny / all | not measured | fine edges, one mask; [card](../../src/continuous_learning/ml/families/int-samhq/README.md) | available (experimental) |
| `int-mobilesam` | MobileSAM vit_t | Apache-2.0 code, MIT weights card [Fact] | 9.66 M [Fact] | vit_t / all | encoder and decoder of the original SAM format | fast mode, same protocol; [card](../../src/continuous_learning/ml/families/int-mobilesam/README.md) | available |

Parameters: `variant`, `multimask` (on: three candidates, the person picks). An accepted candidate becomes polygons, one per
separate part, the same rule as an accepted suggestion.

**Recommended**: GPU `int-sam21` small; CPU `int-sam21` tiny, with `int-mobilesam` as the fast mode (the switch of the S tool).

On diffuse stains SAM tends to pick the whole part or an arbitrary piece, so brush, eraser and polygon (the
polygon tool of Label, docs/UX.md 4.1) stay first class, and "accept the region suggestion and fix with the brush" is offered next to click-to-segment.

Measured by `bench --family int-sam21`: encoder time per image and decoder time per click; "clicks to reach
IoU 0.9" on images that already have one mask next to them (`workers/_sam_clicks.py`: each click goes to the
middle of the largest error, positive on a miss and negative on a spill; at most 20 clicks).

## Networks not included

**Coverage.** The app uses three click-to-segment networks: SAM 2.1, MobileSAM and SAM-HQ. Left out: SAM 3 (gated), tracking-oriented or same-class variants (EdgeTAM, EdgeSAM) and AGPL tools and models of the same class as MobileSAM.

Checked and left out (licence and weights read at the source, 2026-12-01). `SAM 2.1` (`int-sam21`), `MobileSAM` (`int-mobilesam`), `SAM-HQ` (`int-samhq`),
`EfficientSAM`, `EfficientViT-SAM`, `EdgeSAM` and `SAM 3` are covered above or in the table below.

| Network | Source | Reason |
|---|---|---|
| SAM 3 | [facebook/sam3](https://huggingface.co/facebook/sam3) | Gated on Hugging Face (manual approval) and SAM License [Fact]; left out until its licence and gate are accepted by the organisation |
| TinySAM | [xinghaochen/TinySAM](https://github.com/xinghaochen/TinySAM) (Apache-2.0 [Fact]) | Weights on Hugging Face ([xinghaochen/tinysam](https://huggingface.co/xinghaochen/tinysam)); same class as MobileSAM, at best a variant of `int-mobilesam`, not a new family [Estimate] |
| SlimSAM | [czg1225/SlimSAM](https://github.com/czg1225/SlimSAM) (Apache-2.0 [Fact]) | Weights on Hugging Face ([Zigeng/SlimSAM](https://huggingface.co/Zigeng/SlimSAM)); pruned SAM of the MobileSAM class, at best a variant of `int-mobilesam` [Estimate] |
| RepViT-SAM | [THU-MIG/RepViT](https://github.com/THU-MIG/RepViT) (Apache-2.0 [Fact]) | Same class as MobileSAM; last push 2024-06 [Fact]; no Hugging Face weights found in the README [Verify]; at best a variant of `int-mobilesam` |
| Segment-and-Track-Anything | [z-x-yang/Segment-and-Track-Anything](https://github.com/z-x-yang/Segment-and-Track-Anything) | AGPL-3.0 [Fact]: copyleft, refused by the manifest validator |
| RITM | [SamsungLabs/ritm_interactive_segmentation](https://github.com/SamsungLabs/ritm_interactive_segmentation) | Repository not found at the path tried [Verify]; its line continues in SimpleClick and SegNeXt, which are left out as the SAM family already covers clicks |
| OpenWorldSAM | [arXiv 2507.05427](https://arxiv.org/abs/2507.05427) | Text-prompt segmentation on SAM 2, not click or box [Fact: arXiv abstract]; out of scope for a click helper |
| EdgeTAM, EfficientTAM, EfficientSAM, EdgeSAM | [EdgeTAM](https://github.com/facebookresearch/EdgeTAM), [EfficientTAM](https://github.com/yformer/EfficientTAM), [EdgeSAM](https://github.com/chongzhou96/EdgeSAM) | Built for video tracking or for the speed class of MobileSAM; the app has no video and clicks are covered by `int-sam21`, `int-mobilesam` and `int-samhq`. EdgeSAM also carries the NTU S-Lab License, recorded and not the reason [Fact] |
| SimpleClick, SegNeXt (click) | [uncbiag/SimpleClick](https://github.com/uncbiag/SimpleClick) | Click models trained on COCO and LVIS, older than SAM 2.1 and with weaker masks on unseen objects [Estimate]; no new capability over the three SAM families |

## Evaluation

There are no model versions or verdicts for this helper. It is measured by speed (see above) and by the quality of its masks (see the measured section below). See [evaluation.md](evaluation.md) for how model versions are measured.

## Measured through the application (#1084)

Click-to-segment was measured on 100 reference images with a pet of Oxford-IIIT Pet (trimaps as masks): one box around the reference mask, and one click at the point farthest inside it, taking the best of the candidates the application returns. The measure is mIoU with its 95 % bootstrap interval.

| Component | Variant | Box mIoU (95 % interval) | Click mIoU (95 % interval) |
|---|---|---|---|
| `sam21` | SAM 2.1 Hiera-S, f16 | 0.778 (0.753-0.800) | 0.757 (0.720-0.790) |
| `mobilesam` | MobileSAM ViT-T, f16 | 0.730 (0.687-0.765) | 0.698 (0.652-0.738) |
| `samhq` | SAM-HQ ViT-B, f16 | 0.775 (0.747-0.798) | 0.608 (0.554-0.658) |

Results and problems met: https://github.com/karemdm/continuous-learning/issues/1133. SAM 2.1 is the best on both prompts and stays the default. MobileSAM gives up about 0.05 on a box and 0.06 on a click. SAM-HQ matches SAM 2.1 on a box but is clearly weaker on a single click, below the other two.
