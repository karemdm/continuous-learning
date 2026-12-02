# cls-finetune-dinov2

Fine-tuning for image classification on DINOv2 ViT-B/14 (timm `vit_base_patch14_dinov2.lvd142m`, 86 M
parameters, the weights of the component `dinov2`, Apache-2.0) with a new linear head, on every example of the
project (full replay), with the split, training loop, early stopping, levels and export of `cls-finetune-timm`.

| Method | What trains |
|---|---|
| `lora` (default) | low-rank updates (rank 4, 8 or 16) of the `qkv` and `proj` layers of the attention of every block, the head and the final norm; every pretrained weight stays frozen |
| `last_blocks` | the last `unfrozen_blocks` blocks whole, the head and the final norm |

- **LoRA in plain PyTorch**: two small linear layers per attention layer (`LoraLinear` in the worker), folded
  into the layers after the training, so `weights/model.pt` is a plain timm network for prediction and export.
- **When**: once every class has about 50 examples and the last two memory versions showed "No clear
  difference"; Models > Train shows this rule on the row of the family.
- **Limits**: a ViT-B is slow on a CPU (offered with a warning); meant for a GPU.

Worker: `ml/workers/finetune.py`. Sources: https://github.com/facebookresearch/dinov2,
https://huggingface.co/timm/vit_base_patch14_dinov2.lvd142m, https://arxiv.org/abs/2106.09685 (LoRA).
