"""The requirements of each extra the application can install (``ml``, ``sam``, ``onnx``).

One table, written here, so the installation from the interface does not depend on the metadata of the
installed package: it works when the application runs from a source tree and when it was installed before
an extra existed. ``pyproject.toml`` lists the same requirements for ``pip install ".[<extra>]"``; a test
keeps the two equal.
"""

EXTRA_REQUIREMENTS: dict[str, tuple[str, ...]] = {
    "ml": ("torch>=2.2", "timm>=1.0"),
    "sam": (
        "torch>=2.5.1",
        "timm>=1.0",
        "hydra-core>=1.3.2",
        "iopath>=0.1.10",
        "SAM-2 @ git+https://github.com/facebookresearch/sam2@2b90b9f5ceec907a1c18123530e92e794ad901a4",
    ),
    "onnx": ("onnx>=1.16", "onnxruntime>=1.17"),
}


def extra_requirements(extra: str) -> list[str]:
    """Give the requirements pip installs for an extra.

    Args:
        extra: the extra (``sam``).

    Returns:
        The requirement lines; empty when the application does not install that extra.
    """
    return list(EXTRA_REQUIREMENTS.get(extra, ()))
