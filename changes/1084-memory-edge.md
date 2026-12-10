- A fine-tuning whose batch fits the GPU memory only just, so that each step frees and refills the memory cache,
  halves its batch after two such steps in a row, with the same warning, instead of running several times slower.
