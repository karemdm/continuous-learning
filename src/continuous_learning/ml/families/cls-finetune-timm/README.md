# cls-finetune-timm

Fine-tuning for image classification: a pretrained timm network gets a new linear head (one output per class)
and its last blocks are trained on every example of the project (full replay: each version learns from all the
labels a person made, corrected or confirmed; never from reference labels).

| Variant | Network | Weights | Licence | Default on |
|---|---|---|---|---|
| `efficientnet-b0` | EfficientNet-B0 (timm `efficientnet_b0.ra_in1k`), 5.3 M parameters | 21 MB, ImageNet-1k, pinned commit | Apache-2.0 (code and weights, model card of `timm/efficientnet_b0.ra_in1k`) | CPU |
| `dinov2-s` | DINOv2 ViT-S/14 (timm `vit_small_patch14_dinov2.lvd142m`), 22 M parameters | the weights of the component `dinov2` | Apache-2.0 | CUDA, MPS |

- **Split**: train / validation stratified by class and by near-duplicate group (copies never straddle the
  split), seeded; the split is recorded in the model card.
- **Training**: AdamW (head 10 times the learning rate), cosine schedule, label smoothing 0.1, class-balanced
  sampling, augmentation (crop, mirror, brightness; rotations by 90 degrees when the project says its images
  have no orientation), early stopping on the validation macro-F1; the best epoch is kept.
- **Levels**: *Likely* from the margin of the softmax, calibrated on the validation images with the rule of
  the memory family (no *Likely* while the validation has fewer than 30 images); there is no *Don't know*.
- **Export**: ONNX (opset 17) with a JSON of the classes and the preprocessing; checked with ONNX Runtime
  when it is installed.
- **Limits**: slow on CPU (minutes per version on a few hundred images); one heavy job per device.

Worker: `ml/workers/finetune.py`. Sources: https://github.com/huggingface/pytorch-image-models,
https://huggingface.co/timm/efficientnet_b0.ra_in1k, https://github.com/facebookresearch/dinov2.
