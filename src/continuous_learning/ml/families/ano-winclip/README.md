# ano-winclip

WinCLIP for the anomaly type: CLIP compares windows of each image (2 x 2 and 3 x 3 patches) with sentences that
describe the normal and the defective object, so it works with no Normal image (zero-shot); with Normal images it
also compares the windows and patches with those of 1, 2 or 4 of them (`shots`). The image score comes from the
whole image (with the largest few-shot patch when there are shots), the map from the windows. Nothing is trained. A
cold start before any label, and a family to compare with `ano-anomalydino` when there are a few Normal images. The
word that names the object (`object_name`) goes into the sentences. Needs the extra `openclip` (OpenCLIP).

| Variant | Input | Weights | Licence | Default on |
|---|---|---|---|---|
| `vitb16` | 224 px | `laion/CLIP-ViT-B-16-laion2B-s34B-b88K`, `open_clip_model.safetensors` (598 MB), pinned commit and SHA-256 | MIT | CPU, CUDA, MPS |

Worker: `ml/workers/winclip.py`, prompts and windows in `ml/workers/_winclip.py`. Sources: "WinCLIP: Zero-/Few-Shot
Anomaly Classification and Segmentation", CVPR 2023 (arXiv 2303.14814); https://github.com/open-edge-platform/anomalib;
https://github.com/caoyunkang/WinClip; https://huggingface.co/laion/CLIP-ViT-B-16-laion2B-s34B-b88K.
