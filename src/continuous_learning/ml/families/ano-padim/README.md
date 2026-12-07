# ano-padim

PaDiM for the anomaly type: a ResNet trained on ImageNet describes every position of the Normal images (layers 1
to 3 joined on one grid, `features` channels kept at random), every position gets a Gaussian (mean and covariance)
from them, and a patch of a new image scores its Mahalanobis distance to the Gaussian of its position; the image
scores its largest patch. Nothing is trained and the fit is closed form, so it is light and fast, but the images
have to be aligned (the same framing); on varied scenes use `ano-patchcore` or `ano-anomalydino`.

| Variant | Input | Weights | Licence | Default on |
|---|---|---|---|---|
| `resnet18` | 224 or 256 px | `timm/resnet18.a1_in1k`, ImageNet-1k, pinned commit and SHA-256 | Apache-2.0 (the ImageNet-1k data terms are research oriented) | CPU, CUDA, MPS |
| `wrn50` | 224 or 256 px | `timm/wide_resnet50_2.tv_in1k`, ImageNet-1k, pinned commit and SHA-256 | BSD-3-Clause (same note) | |

Worker: `ml/workers/padim.py` (built on `anomalydino.py`), Gaussian in `ml/workers/_gaussian.py`. Sources:
"PaDiM: a Patch Distribution Modeling Framework for Anomaly Detection and Localization", ICPR 2021 (arXiv
2011.08785); https://github.com/open-edge-platform/anomalib; https://huggingface.co/timm/resnet18.a1_in1k.
