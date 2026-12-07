# ano-efficientad

EfficientAD for the anomaly type: a student network is trained on the Normal images of the project to reproduce a
frozen teacher (a patch description network with the weights of the authors) and an autoencoder that rebuilds the
teacher's output through a bottleneck; where the student disagrees with the teacher or the autoencoder, the patch is
abnormal. The student is also penalised on Imagenette images so it does not imitate the teacher outside the Normal
images. Trained per project (`steps`), slow on a CPU, fast to judge an image. Needs about 10 Normal images.

| Variant | Input | Weights | Licence | Default on |
|---|---|---|---|---|
| `small` | 256 px | teacher of the Anomalib release `efficientad_pretrained_weights` (40 MB zip), pinned SHA-256 | Apache-2.0 (distilled from an ImageNet network) | CPU, CUDA, MPS |
| `medium` | 256 px | same zip | Apache-2.0 | |

The penalty images are the Imagenette 160 px archive (99 MB, Apache-2.0, a subset of ImageNet), the component
`imagenette`, downloaded with consent and pinned by SHA-256.

Worker: `ml/workers/efficientad.py`, networks in `ml/workers/_efficientad.py`. Sources: "EfficientAD: Accurate
Visual Anomaly Detection at Millisecond-Level Latencies", WACV 2024 (arXiv 2303.14535);
https://github.com/open-edge-platform/anomalib; https://github.com/nelson1425/EfficientAD;
https://github.com/fastai/imagenette.
