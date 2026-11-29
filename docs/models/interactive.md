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
| `int-sam3` | SAM 3 | SAM License, gated [Fact] | 0.9 B | no (about 8.5 s per image [Verify]) / good | [Verify] | | planned |

Parameters: `variant`, `multimask` (on: three candidates, the person picks), `mask_to_polygon_tolerance`.

**Recommended**: GPU `int-sam21` small; CPU `int-sam21` tiny, with `int-mobilesam` offered as "fast mode".

On diffuse stains SAM tends to pick the whole part or an arbitrary piece, so brush, eraser and polygon stay first
class, and "accept the region suggestion and fix with the brush" is offered next to click-to-segment.

Measured by `bench` on this machine: encoder time per image and decoder time per click; an optional "clicks to reach
IoU 0.9" measure on images that already have masks.

## Evaluation

There are no model versions or verdicts for this helper. It is measured only by speed (see above). See [evaluation.md](evaluation.md) for how model versions are measured.
