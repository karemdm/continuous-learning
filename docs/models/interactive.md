# Interactive segmentation

Click or box to mask, while labelling. It is a tool, not an annotation type: it creates labels (`human` objects, because the
person accepts each mask), never model versions, so it has no verdict.

The image encoder runs once per image and its embedding is cached (`cache/sam/`, key = image id + family + variant);
each click or box runs only the prompt encoder and mask decoder (tens of ms on CPU [Estimate]). The `decode` step
runs in a warm worker in `serve` mode while the annotation view is open.

## Families

| Family id | Network | Licence | Size | CPU / GPU | ONNX | Notes | Status |
|---|---|---|---|---|---|---|---|
| `int-sam21` | SAM 2.1 tiny, small, base+, large | Apache-2.0 code and weights [Fact] | tiny 38.9 M [Fact] | tiny, small / all | encoder and decoder separately; official OpenVINO notebook [Fact] | default | planned |
| `int-mobilesam` | MobileSAM | Code Apache-2.0; weights [Verify] | 9.66 M [Fact] | good / good | export script [Fact] | fast mode; COCO mask AP 39.4 vs 46.1 for SAM [Fact] | planned |
| `int-efficientsam` | EfficientSAM Ti, S | Apache-2.0; weights [Verify] | [Verify] | good / good | official ONNX [Fact] | | planned |
| `int-efficientvitsam` | EfficientViT-SAM L0 | Apache-2.0 [Fact] | 34.8 M [Fact] | unmeasured / good | [Verify] | | planned |
| `int-edgesam` | EdgeSAM | NTU S-Lab License 1.0: research only [Fact] | 9.6 M [Fact] | good / good | [Verify] | licence flagged | planned |
| `int-samhq` | SAM-HQ (B, L, H, Light ViT-Tiny, SAM 2.1 HQ large) | Apache-2.0 code and weights, not gated [Fact] | Light about 10 M [Estimate] | tiny / all | [Verify] | sharper thin structures and edges | planned (#473) |
| `int-edgetam` | EdgeTAM | Apache-2.0 code and weights, not gated [Fact] | [Verify] | good / good | [Verify] | SAM 2 compatible; 22x faster than SAM 2 on video [Fact] | planned (#474) |
| `int-simpleclick` | SimpleClick ViT-B, L, H | MIT code [Fact]; weights on Google Drive, licence unverified | B about 86 M [Estimate] | B slow / good | [Verify] | click-only with refinement; no cached embedding | planned (#476) |
| `int-segnext` | SegNext `vitb_sax1`, `vitb_sax2`, `vitb_sax2_ft` | MIT code [Fact]; weights on Google Drive, licence unverified | 408 to 435 M files [Fact] | [Verify] / good | [Verify] | click, box and scribble prompts | planned (#477) |
| `int-efficienttam` | EfficientTAM Tiny, Small | Apache-2.0 code and weights, not gated [Fact] | [Verify] | good / good | [Verify] | SAM 2 style; keep only if `bench` beats `int-edgetam` | planned (#478) |
| `int-sam3` | SAM 3 | SAM License, gated [Fact] | 0.9 B | no (about 8.5 s per image [Verify]) / good | [Verify] | | planned |

Parameters: `variant`, `multimask` (on: three candidates, the person picks), `mask_to_polygon_tolerance`.

**Recommended**: GPU `int-sam21` small; CPU `int-sam21` tiny, with `int-mobilesam` offered as "fast mode".

On diffuse stains SAM tends to pick the whole part or an arbitrary piece, so brush, eraser and polygon stay first
class, and "accept the region suggestion and fix with the brush" is offered next to click-to-segment.

Measured by `bench` on this machine: encoder time per image and decoder time per click; an optional "clicks to reach
IoU 0.9" measure on images that already have masks.

## Networks not included

Checked and left out (licence and weights read at the source, 2026-12-01). `SAM 2.1` (#227), `MobileSAM` (#243),
`EfficientSAM`, `EfficientViT-SAM`, `EdgeSAM` and `SAM 3` (#244, #57) are already tracked above.

| Network | Source | Reason |
|---|---|---|
| SAM 3 | [facebook/sam3](https://huggingface.co/facebook/sam3) | Gated on Hugging Face (manual approval) and SAM License [Fact]; waits for #57; about 8.5 s per image on CPU [Verify] |
| TinySAM | [xinghaochen/TinySAM](https://github.com/xinghaochen/TinySAM) (Apache-2.0 [Fact]) | Weights on Hugging Face ([xinghaochen/tinysam](https://huggingface.co/xinghaochen/tinysam)); same class as MobileSAM, to be compared as a variant inside #243 with `bench` rather than a new family [Estimate] |
| SlimSAM | [czg1225/SlimSAM](https://github.com/czg1225/SlimSAM) (Apache-2.0 [Fact]) | Weights on Hugging Face ([Zigeng/SlimSAM](https://huggingface.co/Zigeng/SlimSAM)); pruned SAM of the MobileSAM class, to be compared inside #243 with `bench` [Estimate] |
| RepViT-SAM | [THU-MIG/RepViT](https://github.com/THU-MIG/RepViT) (Apache-2.0 [Fact]) | Same class as MobileSAM; last push 2024-06 [Fact]; no Hugging Face weights found in the README [Verify]; fold into the #243 comparison if wanted |
| Segment-and-Track-Anything | [z-x-yang/Segment-and-Track-Anything](https://github.com/z-x-yang/Segment-and-Track-Anything) | AGPL-3.0 [Fact]: copyleft, refused by the manifest validator |
| RITM | [SamsungLabs/ritm_interactive_segmentation](https://github.com/SamsungLabs/ritm_interactive_segmentation) | Repository not found at the path tried [Verify]; its line continues in `int-simpleclick` and `int-segnext` |
| OpenWorldSAM | [arXiv 2507.05427](https://arxiv.org/abs/2507.05427) | Text-prompt segmentation on SAM 2, not click or box [Fact: arXiv abstract]; out of scope for a click helper |

## Evaluation

There are no model versions or verdicts for this helper. It is measured only by speed (see above). See [evaluation.md](evaluation.md) for how model versions are measured.
