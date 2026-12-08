# cls-memory-tips

Classification by examples on the image tower of TIPS (S/14) or TIPSv2 (B/14, L/14), Google DeepMind. The network
is not trained; each image becomes an embedding (the first class token) and a light head (prototype, ridge or
k-NN, chosen from the examples) compares them. Everything after the embedding is the memory loop shared with
`cls-memory-dinov2`.

| Variant | Network | Input | Weights | Default on |
|---|---|---|---|---|
| `tipsv1-s14` | TIPS S/14, 22 M parameters | 448 px | 88 MB | CPU, MPS |
| `tipsv2-b14` | TIPSv2 B/14, 86 M parameters | 448 px | 345 MB | |
| `tipsv2-l14` | TIPSv2 L/14, 303 M parameters | 448 px | 1,216 MB | CUDA |

- **Licence**: Apache-2.0, code and weights; not gated. The files are the vision-only checkpoints of the authors,
  pinned by SHA-256 in `ml/components/tips.json`.
- **No remote code**: the architecture is a compact copy in `ml/workers/_tips.py`; the checkpoint is read as plain
  arrays.
- **Input**: 448 px (224 on request), pixels in [0, 1], no mean and std.
- **Near-duplicate groups**: not computed from these embeddings.
- Experimental, never the recommended family.

Worker: `ml/workers/backbone.py` (loader `_tips.py`). Sources: https://github.com/google-deepmind/tips,
https://huggingface.co/google/tipsv2-b14.
