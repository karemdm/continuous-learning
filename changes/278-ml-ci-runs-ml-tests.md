- The CI job "ml workers" runs the `ml` tests again (#278): it installed torch from the CPU index but torchvision
  from PyPI, the two did not match and `import timm` failed, so every `ml` test was skipped. Both now come from
  the CPU index, and a step fails the job when torch, torchvision or timm cannot be imported.
