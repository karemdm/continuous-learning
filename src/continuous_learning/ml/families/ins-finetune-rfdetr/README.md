# ins-finetune-rfdetr

Separate objects by fine-tuning the instance segmentation head of RF-DETR on the masks of the project. Experimental.

## Method

1. **Data.** Every mask and polygon a person drew, corrected or confirmed (the dataset view of masks, polygons
   rasterised); each is one object with its class. A class needs at least 30 objects.
2. **Targets.** Images are squashed to the input size and mirrored at random; each object goes in with its mask on
   the grid of the mask logits (a quarter of the input side) and the box around it.
3. **Loss.** The one the model computes: focal classification, L1 and generalised IoU on the boxes, and the mask
   loss (cross-entropy and Dice on sampled points), with the Hungarian matching of queries to objects.
4. **Epochs.** After each epoch the validation images are predicted and their mask mAP50 picks the best epoch; the
   training stops after `patience` epochs without a better one. The same optimiser, accumulation, minimum of steps
   and warm start as `det-finetune-rfdetr`.
5. **Prediction.** Each of the best queries gives a class, a score and a mask, stretched to the image. The core
   applies `score_threshold` and the non-maximum suppression per class (`nms_iou`), calibrates *Likely* on the
   validation images and measures mask mAP50 with its interval and n on the reference masks.

## Variants

| Variant | Network | Default |
|---|---|---|
| `seg_nano` | RF-DETR Seg Nano | CPU |
| `seg_small` | RF-DETR Seg Small | GPU |
| `seg_medium` | RF-DETR Seg Medium | |
| `seg_large` | RF-DETR Seg Large | |

## Sources and licence

- RF-DETR: Robinson et al., "RF-DETR: Neural Architecture Search for Real-Time Detection Transformers", 2025; code
  Apache-2.0, <https://github.com/roboflow/rf-detr>.
- Weights: the `Roboflow/rf-detr-seg-nano`, `-small`, `-medium` and `-large` checkpoints on Hugging Face (Apache-2.0
  on their cards), pinned by commit and SHA-256. The larger checkpoints of the authors (XL and 2XL) carry another
  licence and are not in the catalogue.
- This family: Apache-2.0.

## Limits

- Experimental: it needs more masks than the matching families and a long training without a GPU.
- Every new class needs a new training.
- Thin or small objects are limited by the grid of the mask logits.
- ONNX export with the scores, boxes and mask logits of every query; the masks are stretched and thresholded by
  the program that reads the file, as `model.json` says.
