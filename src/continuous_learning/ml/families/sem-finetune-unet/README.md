# sem-finetune-unet

Fine-tuning for regions: a U-Net (`segmentation_models_pytorch`) over a pretrained `timm` encoder learns the
class of every pixel from the masks of the project (full replay: each version learns from all the polygons and
masks a person drew, corrected or confirmed; never from reference masks). Recommended on a GPU from about 50
images with masks; below that, `sem-memory-dense` learns regions by example without training the network.

| Variant | Encoder weights | Licence | Default on |
|---|---|---|---|
| `resnet18` | `timm/resnet18.a1_in1k`, pinned commit | Apache-2.0 | CPU |
| `resnet34` | `timm/resnet34.a1_in1k`, pinned commit | Apache-2.0 | CUDA, MPS |
| `efficientnet-b0` | `timm/efficientnet_b0.ra_in1k`, pinned commit | Apache-2.0 | |

The library is MIT. The weights are those of the components (`resnet`, `efficientnet`): the server downloads
them, verified, with the consent of the person, and the worker loads them into the encoder, so the library never
fetches a checkpoint of its own. The decoder is trained from scratch.

- **Split**: train / validation by the main class of each image and by near-duplicate group, seeded (the split
  of the core). The validation masks only pick the best epoch (mIoU, with the Dice also reported); the measure
  is on the reference masks, apart.
- **Input**: with `tile_size` 0 the image is stretched to `resolution` pixels (a multiple of 32) and the
  probabilities are on that grid. With a tile size the image keeps its scale: the training sees random crops of
  that side and the prediction slides the same window with an overlap, averaging the planes, so the
  probabilities are on the pixels of the image.
- **Training**: cross entropy plus multiclass Dice loss; AdamW with weight decay 1e-4, the encoder at 0.2 times
  the learning rate of the decoder, cosine schedule, random mirror; a minimum number of optimiser steps, so a
  small project runs more epochs than asked; early stop after `patience` epochs without a better validation
  mIoU; the best epoch is kept. Images are decoded one batch at a time.
- **Regions**: the probability of each class (the background plane is left out); the core applies the region
  threshold and stretches the grid to the image. The probabilities are real scores, so the *Likely* level is
  calibrated on the validation images.
- **Classes**: a new class changes the output, so it needs a new training of the whole family.
- **Warm start**: with `inputs.start_weights` of a version with the same classes the training continues from it;
  otherwise it starts from the pretrained encoder.
- **Export**: Models > Versions, "Export to ONNX", writes the U-Net of a version with its softmax: input `image`
  (N, 3, size, size), output `probs` (N, classes + 1, size, size, plane 0 the background), checked against
  ONNX Runtime when it is installed. `model.json` gives the classes in the order of the planes, the
  preprocessing, the windows of the tile mode and how the application reads the planes of the classes
  (stretched to the image, `region_threshold`).
- **Limits**: a training is long on CPU; one heavy job per device.

Worker: `ml/workers/sem_finetune.py`, network in `ml/workers/_unet.py` (extra `segtrain`). Sources:
"U-Net: Convolutional Networks for Biomedical Image Segmentation", 2015 (arXiv 1505.04597);
https://github.com/qubvel-org/segmentation_models.pytorch; https://huggingface.co/timm/resnet34.a1_in1k.
