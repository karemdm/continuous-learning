"""What a version needs to be made again: the app version, the packages of the ML Python and the weights.

Every card keeps a ``lineage``::

    {"app_version": "0.9.3",
     "packages": {"torch": "2.5.1", "numpy": "2.1.0", ...},
     "weights": [{"component", "variant", "repo", "revision", "sha256"}, ...]}

``packages`` names the versions installed in the ML Python, read with ``importlib.metadata`` (nothing is
imported, so it answers in a moment); a package that is not installed is left out, and a Python that does not
answer gives an empty object. A memory version is fitted in the server, so its ``packages`` is empty (its
embeddings name their extractor in ``extractor.fingerprint``). ``weights`` lists the pinned file of each
network the version started from; a network without a download (a test component) is left out.
"""

import json
import subprocess
from collections.abc import Iterable
from pathlib import Path

from continuous_learning import __version__
from continuous_learning.core.storage import JsonObject
from continuous_learning.ml.catalog.component_types import Component, Variant
from continuous_learning.ml.core.runner import CREATION_FLAGS

PACKAGES = (
    "torch",
    "torchvision",
    "transformers",
    "timm",
    "onnx",
    "onnxruntime",
    "numpy",
    "pillow",
    "scikit-learn",
    "safetensors",
)
PACKAGES_TIMEOUT = 60.0  # seconds; reading metadata imports nothing heavy

SCRIPT = (
    "import json, sys\n"
    "from importlib import metadata\n"
    "found = {}\n"
    "for name in sys.argv[1:]:\n"
    "    try:\n"
    "        found[name] = metadata.version(name)\n"
    "    except metadata.PackageNotFoundError:\n"
    "        pass\n"
    "print(json.dumps(found))\n"
)


def package_versions(python: Path | str, names: Iterable[str] = PACKAGES) -> dict[str, str]:
    """Read the versions of the packages installed in a Python, without importing them.

    Args:
        python: the ML Python.
        names: the distribution names to look for.

    Returns:
        Name to version of each package found; empty when the Python does not answer.
    """
    try:
        completed = subprocess.run(
            [str(python), "-I", "-c", SCRIPT, *names],
            capture_output=True,
            timeout=PACKAGES_TIMEOUT,
            check=False,
            creationflags=CREATION_FLAGS,
        )
        lines = completed.stdout.decode("utf-8", errors="replace").strip().splitlines()
        found = json.loads(lines[-1]) if completed.returncode == 0 and lines else {}
    except (OSError, subprocess.SubprocessError, ValueError):
        return {}
    if not isinstance(found, dict):
        return {}
    return {str(name): str(version) for name, version in sorted(found.items())}


def weights_of(parts: Iterable[tuple[Component, Variant]]) -> list[JsonObject]:
    """Describe the pinned weights of the networks a version started from.

    Args:
        parts: each network and its variant.

    Returns:
        ``{component, variant, repo, revision, sha256}`` of each variant with a download, in order.
    """
    return [
        {
            "component": component.id,
            "variant": variant.id,
            "repo": variant.weights.repo,
            "revision": variant.weights.revision,
            "sha256": variant.weights.sha256,
        }
        for component, variant in parts
        if variant.weights is not None
    ]


def version_lineage(python: Path | str | None, parts: Iterable[tuple[Component, Variant]]) -> JsonObject:
    """Build the ``lineage`` of a card.

    Args:
        python: the ML Python, or None when the version used none.
        parts: each network and its variant the version started from.

    Returns:
        ``{app_version, packages, weights}``.
    """
    return {
        "app_version": __version__,
        "packages": {} if python is None else package_versions(python),
        "weights": weights_of(parts),
    }
