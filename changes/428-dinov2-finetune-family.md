- DINOv2 ViT-B/14 fine-tuning family (#428): `cls-finetune-dinov2` trains DINOv2 ViT-B/14 with a linear head on
  all the examples, by LoRA (rank 4, 8 or 16 updates of the attention layers of every block, written in plain
  PyTorch and folded into the network after the training, so prediction and the ONNX export read a plain timm
  network) or by its last blocks, with the training, cancel, measure, card and export of `cls-finetune-timm`.
  Models > Train shows the rule of the family on its row: recommended once every class has about 50 examples
  and the last two memory versions showed No clear difference, with how far the type is from it (`advice` in
  the state of `GET .../models`).
