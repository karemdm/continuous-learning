"""What the benchmarks measure when the command line does not say (apart, so ``--help`` loads no ML code)."""

DEFAULT_DEVICE = "auto"  # the device the benchmarks ask for: the best one the ML Python has
DEFAULT_N = 200
DEFAULT_COMPONENT = "dinov2-s"
DEFAULT_FAMILY_N = 20  # a detection family segments every image: fewer images by default
