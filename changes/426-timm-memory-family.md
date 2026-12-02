- ConvNeXt or EfficientNet memory family (#426): `cls-memory-timm` learns from examples like
  `cls-memory-dinov2`, on the frozen ImageNet features of ConvNeXt-T (component `convnext`, 114 MB) or
  EfficientNet-B0 (component `efficientnet`, 21 MB), both Apache-2.0, downloaded once with consent. The variant
  of the family chooses its backbone (`POST .../learn` with `{"family": "cls-memory-timm", "variant":
  "efficientnet-b0"}`), the backbone worker now runs CNNs too, and the family is listed in the family step of
  Models > Train.
