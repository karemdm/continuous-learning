- Opt-in GPU tests (`pytest -m gpu`): the device probe and `auto` with a CUDA device, a backbone worker on
  `cuda:0` against the CPU, and a fine-tuning on `cuda:0` whose weights answer the same on the CPU.
