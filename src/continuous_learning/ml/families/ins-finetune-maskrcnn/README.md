# ins-finetune-maskrcnn

Fine-tuning for separate objects: the Mask R-CNN ResNet-50 FPN of `torchvision` (a region proposal network, a
box head and a mask head over a ResNet-50 with a feature pyramid) gets new box and mask heads, one output per
class, and is trained on every object of the project (full replay: each version learns from all the masks and
polygons a person drew, corrected or confirmed; never from reference masks). For about 30 objects per class and
more; below that, `ins-matching-ntt` finds objects by example without training.

| Variant | Weights | Licence | Default on |
|---|---|---|---|
| `r50fpn` | `maskrcnn_resnet50_fpn_coco`, from the torchvision host, SHA-256 pinned | code BSD-3-Clause; the terms of the COCO-trained weights are not stated by torchvision [Verify] | all |

The licence is recorded as `custom` and not verified: read the terms of the weights before using the model
outside research. The weights are downloaded, verified, with the consent of the person; the worker never
downloads anything.

- **Split**: train / validation by the main class of each image and by near-duplicate group, seeded (the split
  of the core). The validation objects only pick the best epoch (mask AP50 at IoU 0.5); the measure is on the
  reference masks, apart.
- **Training**: the loss of the model (classification and box regression of the proposals and of the box head,
  and the per-pixel loss of the masks); SGD with momentum 0.9 and weight decay 5e-4, a cosine schedule, random
  mirror, frozen batch norm, the stem and the first residual stage frozen; the box of each object is the box
  of its mask; a minimum number of optimiser steps, so a small project runs more epochs than asked; early stop
  after `patience` epochs without a better validation AP50; the best epoch is kept. Images are decoded one
  batch at a time, at their own size (the network resizes them to `resolution` on the short side).
- **Objects**: up to 100 per image, each with its class, its score and its mask at the size of the image; the
  core applies the score threshold and the mask suppression per class.
- **Levels**: *Likely* from the score, calibrated on the validation images with the rule of the segmentation
  families.
- **Classes**: a new class changes the heads, so it needs a new training of the whole family.
- **Warm start**: with `inputs.start_weights` of a version with the same classes the training continues from
  it; otherwise it starts from the COCO weights.
- **Export**: ONNX (opset 17), the whole network as it predicts on one image of any size: the proposals, the
  suppression and the pasting of the masks are in the graph. It gives the scores, labels, boxes in pixels and the
  mask probabilities pasted on the image; the worker checks the file against PyTorch in ONNX Runtime.
- **Limits**: a training is long on CPU; one heavy job per device.

Worker: `ml/workers/ins_finetune.py`, network in `ml/workers/_maskrcnn.py` (extra `maskrcnn`). Sources: "Mask
R-CNN", 2017 (arXiv 1703.06870); https://github.com/pytorch/vision.
