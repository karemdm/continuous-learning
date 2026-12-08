# ano-dinomaly

Dinomaly for the anomaly type: a frozen DINOv2 encoder with registers gives the patch tokens of eight of its middle
blocks; a decoder (a small MLP bottleneck with dropout on its input, then eight transformer blocks) is trained on the
Normal images of the project to rebuild them, and the distance between the encoder and the decoder tokens (one minus
the cosine, on two groups of layers) is the map; the image scores its largest value. The well rebuilt patches weigh
less in the loss, as in the paper. Trained per project (`steps`), slow on a CPU. It wants more Normal images than
`ano-anomalydino` (about 10 to train and to leave 5 out for the threshold); with fewer use `ano-anomalydino`.

| Variant | Input | Weights | Licence | Default on |
|---|---|---|---|---|
| `vits14` | 224 or 448 px | `timm/vit_small_patch14_reg4_dinov2.lvd142m`, pinned commit and SHA-256 | Apache-2.0 | CPU |
| `vitb14` | 224 or 448 px | `timm/vit_base_patch14_reg4_dinov2.lvd142m`, pinned commit and SHA-256 | Apache-2.0 | CUDA, MPS |

The authors ask to acknowledge their work in derived work: this is the acknowledgement. Worker:
`ml/workers/dinomaly.py` (built on `efficientad.py`), decoder and losses in `ml/workers/_dinomaly.py`. Sources:
"Dinomaly: The Less Is More Philosophy in Multi-Class Unsupervised Anomaly Detection", CVPR 2025 (arXiv 2405.14325);
https://github.com/guojiajeremy/Dinomaly; https://github.com/open-edge-platform/anomalib;
https://huggingface.co/timm/vit_base_patch14_reg4_dinov2.lvd142m.
