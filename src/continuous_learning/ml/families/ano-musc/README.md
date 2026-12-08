# ano-musc

MuSc for the anomaly type: no Normal label is needed. DINOv2 gives the features of four middle blocks; every patch of an
image takes its distance to the nearest patch of each other image of the pool and the mean of the smallest
`closest_share` of those distances; the image scores its top 1% patches. The pool is the Normal images, when there are
any, and the images to predict. It assumes most images are normal, is weak under about 20 images and is never a verdict:
the order helps to pick candidates to label. Nothing is trained.

| Variant | Input | Weights | Licence | Default on |
|---|---|---|---|---|
| `vits14` | 224 or 448 px | the DINOv2 ViT-S/14 of the component `dinov2` | Apache-2.0 | CPU |
| `vitb14` | 224 or 448 px | the DINOv2 ViT-B/14 of the component `dinov2` | Apache-2.0 | CUDA, MPS |

Code: MIT; the authors offer a commercial licence on request, so the chip reads custom (this tool is non-commercial).
Worker: `ml/workers/musc.py` (built on `anomalydino.py`), scoring in `ml/workers/_musc.py`. Sources: "MuSc: Zero-Shot
Industrial Anomaly Classification and Segmentation with Mutual Scoring of the Unlabeled Images", ICLR 2024 (arXiv
2401.16753); https://github.com/HUST-SLOW/MuSc; https://github.com/HUST-SLOW/MuSc-V2.
