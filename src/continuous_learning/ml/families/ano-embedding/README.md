# ano-embedding

Anomaly detection from Normal images alone, without training, on the whole image: DINOv3 describes every image
by one vector (its class token), the vectors of the Normal images form a bank, and an image far from every
vector of the bank is abnormal. Experimental (`maturity` in the manifest): offered under "More families".

## Why a whole-image family

The patch families (`ano-anomalydino`, `ano-musc`, `ano-winclip`) look for a piece that has no look-alike. A
defect of position (a part shifted, tilted, missing or covered) has none: every piece of the image is a piece of
a good image. The class token sees the layout of the whole image, so such an image sits far from the Normal ones.
The measures are in [docs/models/anomaly.md](../../../../../docs/models/anomaly.md).

## Method

1. **Bank.** `fit` runs DINOv3 on every Normal image at the chosen size and keeps its L2-normalised class token,
   one row per image, in `bank.npz`. Nothing is trained and no weights are downloaded beyond the DINOv3
   component the classification families already use.
2. **Score.** The cosine distance of an image to its `k` nearest Normal images (`k = 1` by default). The map of an
   image is one cell holding that score; there is no foreground mask.
3. **Threshold.** Each Normal image is also scored against the bank without itself and without its
   near-duplicate group (leave one out); the core picks the threshold and the levels in words from those scores.

The artefact is `bank.npz`, the one-cell maps (`anomaly/<image id>.npy`) and the global embedding of every
image, which the core uses to order the images.

## Variants

| Variant | Network | Default on |
|---|---|---|
| `vits16` | DINOv3 ViT-S/16 (timm copy, not gated) | every device |

## Parameters

| Parameter | Default | Meaning |
|---|---|---|
| `resolution` | 224 | 224 or 448 px, a multiple of the patch |
| `k` | 1 | Normal images each image is compared with |

## Limits

- It tells that an image is unlike the Normal ones; it does not say where. The map is one cell.
- It needs at least 5 Normal images for a threshold, as the other families.
- Licence: the DINOv3 License (custom), recorded in the card of every version.

Worker: `ml/workers/globalembedding.py`, on the AnomalyDINO worker. Sources: DINOv3 (Siméoni et al., 2025); the
cosine nearest-neighbour score is the image-level rule of AnomalyDINO (Damm et al., WACV 2025) applied to the
class token.
