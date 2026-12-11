# Notice

The modules in this folder (except `__init__.py`) are the model code of DEIMv2 needed to run and fine-tune its
HGNetv2 variants (Atto, Femto, Pico and N): the backbone (`hgnetv2.py`, `common.py`), the encoders
(`hybrid_encoder.py`, `lite_encoder.py`), the decoder (`decoder.py`, `dfine_parts.py`, `deim_utils.py`,
`dfine_utils.py`, `denoising.py`, `utils.py`), and the loss (`criterion.py`, `matcher.py`, `box_ops.py`).

- Source: https://github.com/Intellindust-AI-Lab/DEIMv2, commit `bb2376066a688acf22d3b267aec7bf36a9174cf7`
  (`engine/backbone`, `engine/deim`).
- Licence: the DEIMv2 License, in `LICENSE.md` next to this notice: research and other non-commercial use only,
  for the code and for the weights. Parts that DEIMv2 took from D-FINE, DEIM and RT-DETR keep their own
  licences (Apache-2.0), whose copyright lines stay in the headers of the files.
- Changes: the configuration registry of the authors, the distributed training calls, the downloads of
  pretrained backbones, the console prints and the unused architectures were removed, and the imports were
  adjusted to this package. The network and the loss are otherwise unchanged.
- The folder is exempt from the style, typing and docstring rules of the project (it is third-party code).
