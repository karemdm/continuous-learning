"""The requirements of each extra the application can install (``ml``, ``sam``, ``onnx``, the detectors).

One table, written here, so the installation from the interface does not depend on the metadata of the
installed package: it works when the application runs from a source tree and when it was installed before
an extra existed. ``pyproject.toml`` lists the same requirements for ``pip install ".[<extra>]"``; a test
keeps the two equal, also for the core requirements (``dependencies``).

Removing an extra removes only its **exclusive** packages: the names of its requirements minus those of the
extras that stay, of the core and of the application itself, which are never removable.
"""

from collections.abc import Iterable
from dataclasses import dataclass

from continuous_learning.core.errors_ml import MlPythonUnavailable
from continuous_learning.ml.envs.devices import DeviceProbe
from continuous_learning.ml.envs.orphans import requirement_name

APP_PACKAGE = "continuous-learning"
CORE_REQUIREMENTS: tuple[str, ...] = (
    "fastapi>=0.115",
    "starlette>=0.49.1",
    "opentelemetry-api<1.46",
    "uvicorn>=0.30",
    "h11>=0.16",
    "jinja2>=3.1.6",
    "python-multipart>=0.0.22",
    "pydantic>=2.7",
    "numpy>=1.26",
    "pillow>=11.3",
    "psutil>=5.9",
)

EXTRA_REQUIREMENTS: dict[str, tuple[str, ...]] = {
    "ml": ("torch>=2.8,<2.17", "timm>=1.0.20"),
    "sam": (
        "torch>=2.8,<2.17",
        "timm>=1.0.20",
        "hydra-core>=1.3.2",
        "iopath>=0.1.10",
        "SAM-2 @ git+https://github.com/facebookresearch/sam2@2b90b9f5ceec907a1c18123530e92e794ad901a4",
    ),
    "mobilesam": (
        "torch>=2.8,<2.17",
        "timm>=1.0",
        "mobile_sam @ git+https://github.com/ChaoningZhang/MobileSAM@f706ad9c4eb7f219c00d9050e46328518ffb65d2",
    ),
    "samhq": ("torch>=2.8,<2.17", "torchvision>=0.23,<0.30", "timm>=1.0.20", "segment-anything-hq>=0.3,<0.4"),
    "onnx": ("onnx>=1.17", "onnxruntime>=1.17"),
    "rfdetr": ("torch>=2.8,<2.17", "transformers>=5.9,<6", "scipy>=1.11"),
    "dfine": ("torch>=2.8,<2.17", "transformers>=5.9,<6", "scipy>=1.11"),
    "deimv2": ("torch>=2.8,<2.17", "torchvision>=0.23,<0.30", "scipy>=1.11", "safetensors>=0.4"),
    "maskrcnn": ("torch>=2.8,<2.17", "torchvision>=0.23,<0.30", "safetensors>=0.4"),
    "segtrain": ("torch>=2.8,<2.17", "timm>=1.0", "segmentation-models-pytorch>=0.5", "safetensors>=0.4"),
    "segformer": ("torch>=2.8,<2.17", "transformers>=5.9,<6", "safetensors>=0.4"),
    "owl": ("torch>=2.8,<2.17", "transformers>=5.9,<6"),
    "seggpt": ("torch>=2.8,<2.17", "transformers>=5.9,<6", "safetensors>=0.4"),
    "umap": ("umap-learn>=0.5", "scikit-learn>=1.5"),
    "video": ("opencv-python-headless>=4.10",),
    "openclip": (
        "torch>=2.8,<2.17",
        "torchvision>=0.23,<0.30",
        "timm>=1.0",
        "open_clip_torch>=2.24",
        "safetensors>=0.4",
        "transformers>=5.9,<6",
    ),
}

# The licence of each package an extra installs, by its normalized name (``requirement_name``), as each
# project publishes it; the licences of the models stay with the families and their weights.
PACKAGE_LICENCES: dict[str, str] = {
    "torch": "BSD-3-Clause",
    "torchvision": "BSD-3-Clause",
    "timm": "Apache-2.0",
    "hydra-core": "MIT",
    "iopath": "MIT",
    "sam-2": "Apache-2.0",
    "mobile-sam": "Apache-2.0",
    "segment-anything-hq": "Apache-2.0",
    "onnx": "Apache-2.0",
    "onnxruntime": "MIT",
    "transformers": "Apache-2.0",
    "scipy": "BSD-3-Clause",
    "safetensors": "Apache-2.0",
    "segmentation-models-pytorch": "MIT",
    "umap-learn": "BSD-3-Clause",
    "scikit-learn": "BSD-3-Clause",
    "open-clip-torch": "MIT",
    "opencv-python-headless": "Apache-2.0",
}
# Where the main package of each extra comes from (the one that gives the extra its purpose).
EXTRA_SOURCES: dict[str, str] = {
    "ml": "https://github.com/pytorch/pytorch",
    "sam": "https://github.com/facebookresearch/sam2",
    "mobilesam": "https://github.com/ChaoningZhang/MobileSAM",
    "samhq": "https://github.com/SysCV/sam-hq",
    "onnx": "https://github.com/onnx/onnx",
    "rfdetr": "https://github.com/huggingface/transformers",
    "dfine": "https://github.com/huggingface/transformers",
    "deimv2": "https://github.com/pytorch/vision",
    "maskrcnn": "https://github.com/pytorch/vision",
    "segtrain": "https://github.com/qubvel-org/segmentation_models.pytorch",
    "segformer": "https://github.com/huggingface/transformers",
    "owl": "https://github.com/huggingface/transformers",
    "seggpt": "https://github.com/huggingface/transformers",
    "umap": "https://github.com/lmcinnes/umap",
    "video": "https://github.com/opencv/opencv-python",
    "openclip": "https://github.com/mlfoundations/open_clip",
}


@dataclass(frozen=True)
class StandaloneExtra:
    """An extra no family names: a feature of its own that the interface installs on request.

    ``umap`` is the better layout of the Curation map; ``onnx`` is what the ONNX export of a version needs
    (the export window offers it when the export is refused for want of it); ``video`` reads the videos an
    import takes frames from.

    Attributes:
        extra: the extra (``umap``, ``onnx``, ``video``).
        requires: the import names that tell it is installed in the ML Python.
        licence: the licence block shown before installing (``code``).
        optional: import names the probe also looks for, which the feature uses when they are there
            (``onnxruntime`` checks an exported file; the export works without it).
    """

    extra: str
    requires: tuple[str, ...]
    licence: dict[str, str]
    optional: tuple[str, ...] = ()


STANDALONE_EXTRAS: dict[str, StandaloneExtra] = {
    "umap": StandaloneExtra("umap", ("umap", "sklearn"), {"code": "BSD-3-Clause"}),
    "onnx": StandaloneExtra("onnx", ("onnx",), {"code": "Apache-2.0, MIT"}, ("onnxruntime",)),
    "video": StandaloneExtra("video", ("cv2",), {"code": "Apache-2.0"}),
}


def standalone_modules() -> list[str]:
    """List the import names the device probe looks for to tell whether a standalone extra is installed.

    Returns:
        The names.
    """
    return [name for item in STANDALONE_EXTRAS.values() for name in (*item.requires, *item.optional)]


def missing_extra(devices: DeviceProbe, extra: str) -> list[str]:
    """Tell which modules of a standalone extra the ML Python lacks, once it answers.

    Args:
        devices: the device probe.
        extra: the standalone extra (``onnx``, ``video``, ``umap``).

    Returns:
        The import names of the extra not installed there (empty when it is installed).

    Raises:
        MlPythonUnavailable: if the ML Python does not answer, so nothing can be told about the extra.
    """
    probe = devices.get()
    if not probe.ok:
        raise MlPythonUnavailable(probe.python, str(probe.error_params.get("reason", "")))
    return probe.missing(STANDALONE_EXTRAS[extra].requires)


def extra_requirements(extra: str) -> list[str]:
    """Give the requirements pip installs for an extra.

    Args:
        extra: the extra (``sam``).

    Returns:
        The requirement lines; empty when the application does not install that extra.
    """
    return list(EXTRA_REQUIREMENTS.get(extra, ()))


def protected_packages() -> frozenset[str]:
    """Give the packages no removal touches: the core requirements and the application itself.

    Returns:
        Their normalized names.
    """
    return frozenset({requirement_name(APP_PACKAGE), *(requirement_name(line) for line in CORE_REQUIREMENTS)})


def kept_packages(extra: str, remaining: Iterable[str]) -> set[str]:
    """Give the packages that stay when an extra is removed: the core, the application and the other extras.

    Args:
        extra: the extra to remove (``ml``).
        remaining: the extras that stay installed.

    Returns:
        Their normalized names.
    """
    kept = set(protected_packages())
    for other in remaining:
        if other != extra:
            kept.update(requirement_name(line) for line in EXTRA_REQUIREMENTS.get(other, ()))
    return kept


def removable_packages(extra: str, remaining: Iterable[str]) -> list[str]:
    """Give the packages removing an extra uninstalls: those only it needs.

    Args:
        extra: the extra to remove (``ml``).
        remaining: the extras that stay installed.

    Returns:
        The normalized names of its requirements that no remaining extra, no core requirement and not the
        application itself name, sorted; empty for an unknown extra.
    """
    kept = kept_packages(extra, remaining)
    names = {requirement_name(line) for line in EXTRA_REQUIREMENTS.get(extra, ())}
    return sorted(name for name in names if name and name not in kept)


def sharing_extras(extra: str, others: Iterable[str]) -> list[str]:
    """Give the extras that also need a package of an extra, beyond the core and the application.

    Args:
        extra: the extra (``ml``).
        others: the extras to look at (the installed ones).

    Returns:
        Those of ``others`` that name one of its packages, sorted; never the extra itself.
    """
    protected = protected_packages()
    names = {requirement_name(line) for line in EXTRA_REQUIREMENTS.get(extra, ())} - protected
    return sorted(
        other
        for other in set(others)
        if other != extra and names & {requirement_name(line) for line in EXTRA_REQUIREMENTS.get(other, ())}
    )


def extra_licences(extra: str) -> list[str]:
    """Give the licences of the packages an extra installs.

    Args:
        extra: the extra (``sam``).

    Returns:
        The distinct licences, sorted; empty for an unknown extra.
    """
    names = {requirement_name(line) for line in EXTRA_REQUIREMENTS.get(extra, ())}
    return sorted({PACKAGE_LICENCES[name] for name in names if name in PACKAGE_LICENCES})
