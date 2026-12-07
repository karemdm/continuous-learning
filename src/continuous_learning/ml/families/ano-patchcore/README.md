# ano-patchcore

PatchCore for the anomaly type: a WideResNet-50-2 trained on ImageNet describes every patch of the Normal images
(layers 2 and 3, averaged over 3 x 3 neighbours and joined), a greedy coreset keeps the share `coreset_ratio` of
them (at least 1024 rows) as the bank, and a patch of a new image scores its distance to the nearest bank patch;
the image scores its largest patch. Nothing is trained. The comparison family when there are hundreds of Normal
images; below a few Normal images use `ano-anomalydino`.

| Variant | Input | Weights | Licence | Default on |
|---|---|---|---|---|
| `wrn50` | 224, 256 or 320 px | `timm/wide_resnet50_2.tv_in1k`, ImageNet-1k, pinned commit and SHA-256 | BSD-3-Clause (the ImageNet-1k data terms are research oriented) | CPU, CUDA, MPS |

Worker: `ml/workers/patchcore.py` (built on `anomalydino.py`), coreset in `ml/workers/_coreset.py`. Sources:
"Towards Total Recall in Industrial Anomaly Detection", CVPR 2022 (arXiv 2106.08265);
https://github.com/open-edge-platform/anomalib; https://github.com/amazon-science/patchcore-inspection;
https://huggingface.co/timm/wide_resnet50_2.tv_in1k.
