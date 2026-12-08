# cls-memory-bioclip2

Classification by examples on the image tower of BioCLIP (ViT-B/16) or BioCLIP 2 (ViT-L/14), CLIP networks
trained on photos of living things (Imageomics, TreeOfLife). The network is not trained; each image becomes an
embedding and a light head (prototype, ridge or k-NN, chosen from the examples) compares them. Everything after
the embedding is the memory loop shared with `cls-memory-dinov2`.

| Variant | Network | Input | Weights | Default on |
|---|---|---|---|---|
| `bioclip-vitb16` | BioCLIP ViT-B/16, 86 M parameters | 224 px | 599 MB | CPU, MPS |
| `bioclip2-vitl14` | BioCLIP 2 ViT-L/14, 304 M parameters | 224 px | 1,711 MB | CUDA |

- **Only for biological images** (species, insects, plants, animals); experimental and never the recommended family.
- **Licence**: MIT, code and weights; not gated. Weights pinned by commit and SHA-256 in
  `ml/components/bioclip.json`. The file holds the image and the text tower; only the image tower is used.
- **Library**: OpenCLIP (`open_clip_torch`, extra `openclip`); a `.bin` checkpoint is read as tensors only.
- **Near-duplicate groups**: not computed from these embeddings.

Worker: `ml/workers/backbone.py` (loader `_openclip.py`). Sources: https://github.com/Imageomics/bioclip-2,
https://huggingface.co/imageomics/bioclip-2.
