- The default test run passes on a machine with a GPU: the tests that checked where an embedding or SAM job runs
  expect the best device found, and the AnomalyDINO default size is checked on the CPU (#1156).
