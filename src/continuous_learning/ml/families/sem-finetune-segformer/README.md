# sem-finetune-segformer

Fine-tuning for regions: a SegFormer (`transformers`, `SegformerForSemanticSegmentation`) learns the class of
every pixel from the masks of the project (full replay: each version learns from all the polygons and masks a
person drew, corrected or confirmed; never from reference masks). It is the sibling of `sem-finetune-unet`, with
the same worker loop, parameters and files; the network is a Mix Transformer encoder with a light MLP decoder,
both pretrained on ADE20K, instead of a CNN encoder with a decoder trained from scratch. For dozens of images
with masks or more; below that, the families by example (`sem-matching-*`, `sem-memory-dense`) learn regions
without training the network.

| Variant | Weights | Licence | Default on |
|---|---|---|---|
| `b0` | `nvidia/segformer-b0-finetuned-ade-512-512`, pinned commit (3.7 M parameters) | NVIDIA Source Code License | CPU |
| `b1` | `nvidia/segformer-b1-finetuned-ade-512-512`, pinned commit (13.7 M) | NVIDIA Source Code License | CUDA, MPS |
| `b2` | `nvidia/segformer-b2-finetuned-ade-512-512`, pinned commit (27.4 M) | NVIDIA Source Code License | |

The code and the weights are under the NVIDIA Source Code License, for research or evaluation use (the family is
marked `research_only`). The weights are those of the `segformer` component: the server downloads them, ungated
and verified, with the consent of the person; the worker builds the network from the architecture of the variant
and loads them, so the library never fetches a checkpoint of its own. The class head of the checkpoint (150
ADE20K classes) is replaced by one for the classes of the project.

- **Split, input, regions, classes, warm start**: as `sem-finetune-unet` (the split of the core; `resolution` or
  `tile_size`, a multiple of 32; the probability of each class, the background plane left out).
- **Training**: the decoder answers at a quarter of the input side; its logits are stretched back to the input
  before the loss. Cross entropy plus multiclass Dice loss; AdamW with weight decay 1e-2, the encoder at 0.2
  times the learning rate of the decoder, cosine schedule, random mirror; a minimum number of optimiser steps;
  early stop after `patience` epochs without a better validation mIoU; the best epoch is kept.
- **Export**: Models > Versions, "Export to ONNX", writes the SegFormer of a version with the stretch to the input
  side and the softmax: input `image` (N, 3, size, size), output `probs` (N, classes + 1, size, size, plane 0
  the background), checked against ONNX Runtime when it is installed.
- **Limits**: thin structures a few pixels wide are found less well than with the U-Net, whose decoder works at
  the full input side; a training is long on CPU; one heavy job per device.

Worker: `ml/workers/sem_finetune.py`, network in `ml/workers/_segformer.py` (extra `segformer`). Sources:
"SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers", 2021 (arXiv 2105.15203);
https://github.com/NVlabs/SegFormer; https://huggingface.co/nvidia/segformer-b0-finetuned-ade-512-512.
