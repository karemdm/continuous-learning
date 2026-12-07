# cls-memory-pe

Classification by examples on the image tower of the Perception Encoder Core (PE-Core, Meta, timm
`vit_pe_core_*.fb`): the network is not trained; each image becomes an embedding (attention pooling, L2
normalised) and a light head (prototype, ridge or k-NN, chosen from the examples) compares them. Everything after
the embedding is the memory loop shared with `cls-memory-dinov2`.

| Variant | Network | Input | Weights | Default on |
|---|---|---|---|---|
| `vit-t384` | ViT-T/16, 6 M parameters | 384 px | 25 MB | |
| `vit-s384` | ViT-S/16, 24 M parameters | 384 px | 95 MB | CPU, CUDA, MPS |
| `vit-b224` | ViT-B/16, 93 M parameters | 224 px | 375 MB | |
| `vit-l336` | ViT-L/14, 316 M parameters | 336 px | 1,269 MB | |

- **Licence**: Apache-2.0, code and weights; not gated. Weights pinned by commit and SHA-256 in
  `ml/components/pe.json`.
- **Input size**: fixed by each checkpoint (the variant sets it); mean and std 0.5.
- **Near-duplicate groups**: not computed from these embeddings (CLIP-style vectors sit too close together).

Worker: `ml/workers/backbone.py`. Sources: https://github.com/facebookresearch/perception_models,
https://huggingface.co/collections/timm/perception-encoder.
