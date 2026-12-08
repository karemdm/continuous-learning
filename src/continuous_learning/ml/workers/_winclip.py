"""The prompts and the window scoring of the WinCLIP worker (``ano-winclip``), NumPy only.

WinCLIP (Jeong et al., CVPR 2023) scores an image with a CLIP model in two ways that this module supports
without torch, so they can be tested:

- **Prompts**: the normal and the abnormal state of an object are described by an ensemble of sentences (the
  state words times the templates of the paper); the text embeddings of each state are averaged and
  normalised. An image or a window is abnormal in proportion to ``abnormal_probability``: the softmax of its
  cosine similarities to the two states, with the temperature of CLIP.
- **Windows**: the patch grid is covered by square windows of ``scale`` x ``scale`` patches at stride 1
  (``window_indices``); each window is embedded alone and scored. The score of a patch is the harmonic mean
  of the scores of the windows that contain it (``patch_scores``), so one confident normal window is enough
  to clear a patch; the maps of the scales are averaged.
"""

import numpy as np

TEMPERATURE = 100.0  # the logit scale of CLIP
EPSILON = 1e-6
NORMAL_STATES = (
    "{}",
    "flawless {}",
    "perfect {}",
    "unblemished {}",
    "{} without flaw",
    "{} without defect",
    "{} without damage",
)
ABNORMAL_STATES = ("damaged {}", "broken {}", "{} with flaw", "{} with defect", "{} with damage")
TEMPLATES = (
    "a cropped photo of the {}.",
    "a cropped photo of a {}.",
    "a close-up photo of the {}.",
    "a close-up photo of a {}.",
    "a bright photo of the {}.",
    "a bright photo of a {}.",
    "a dark photo of the {}.",
    "a dark photo of a {}.",
    "a photo of the {} for visual inspection.",
    "a photo of a {} for visual inspection.",
    "a photo of the {}.",
    "a photo of a {}.",
)


def prompts(name: str) -> tuple[list[str], list[str]]:
    """Write the sentences that describe the normal and the abnormal object.

    Args:
        name: what the images show (``object``, ``bottle``).

    Returns:
        ``(normal sentences, abnormal sentences)``: every state word in every template.
    """
    normal = [template.format(state.format(name)) for state in NORMAL_STATES for template in TEMPLATES]
    abnormal = [template.format(state.format(name)) for state in ABNORMAL_STATES for template in TEMPLATES]
    return normal, abnormal


def abnormal_probability(similarities: np.ndarray) -> np.ndarray:
    """Turn the cosine similarities to the two states into the probability of the abnormal one.

    Args:
        similarities: float32 ``(n, 2)``: column 0 the normal state, column 1 the abnormal one.

    Returns:
        float32 ``(n,)``, from 0 to 1.
    """
    logits = TEMPERATURE * similarities.astype(np.float64)
    logits -= logits.max(axis=1, keepdims=True)
    exponent = np.exp(logits)
    result: np.ndarray = (exponent[:, 1] / exponent.sum(axis=1)).astype(np.float32)
    return result


def window_indices(grid: int, scale: int) -> np.ndarray:
    """List the patches of every window of a scale, stride 1.

    Args:
        grid: the side of the patch grid.
        scale: the side of a window in patches.

    Returns:
        int64 ``(windows, scale * scale)``, the row-major patch numbers of each window, windows in row-major
        order of their top-left patch.

    Raises:
        ValueError: if the window does not fit in the grid.
    """
    if not 1 <= scale <= grid:
        raise ValueError(f"a window of {scale} does not fit in a grid of {grid}")
    steps = np.arange(grid - scale + 1)
    rows, cols = np.meshgrid(steps, steps, indexing="ij")
    inside = np.arange(scale)
    patch = (inside[:, None] * grid + inside[None, :]).reshape(-1)
    result: np.ndarray = (rows.reshape(-1, 1) * grid + cols.reshape(-1, 1) + patch[None, :]).astype(np.int64)
    return result


def patch_scores(window_scores: np.ndarray, grid: int, scale: int) -> np.ndarray:
    """Give each patch the harmonic mean of the scores of the windows that contain it.

    Args:
        window_scores: float32 ``(windows,)``, in the order of ``window_indices``.
        grid: the side of the patch grid.
        scale: the side of a window.

    Returns:
        float32 ``(grid, grid)``.
    """
    indices = window_indices(grid, scale)
    inverse = np.zeros(grid * grid, dtype=np.float64)
    count = np.zeros(grid * grid, dtype=np.float64)
    reciprocal = 1.0 / np.maximum(window_scores.astype(np.float64), EPSILON)
    np.add.at(inverse, indices.reshape(-1), np.repeat(reciprocal, indices.shape[1]))
    np.add.at(count, indices.reshape(-1), 1.0)
    result: np.ndarray = (count / inverse).reshape(grid, grid).astype(np.float32)
    return result


def mean_patch_scores(window_scores: np.ndarray, grid: int, scale: int) -> np.ndarray:
    """Give each patch the mean of the scores of the windows that contain it.

    Args:
        window_scores: float32 ``(windows,)``, in the order of ``window_indices``.
        grid: the side of the patch grid.
        scale: the side of a window.

    Returns:
        float32 ``(grid, grid)``.
    """
    indices = window_indices(grid, scale)
    total = np.zeros(grid * grid, dtype=np.float64)
    count = np.zeros(grid * grid, dtype=np.float64)
    np.add.at(total, indices.reshape(-1), np.repeat(window_scores.astype(np.float64), indices.shape[1]))
    np.add.at(count, indices.reshape(-1), 1.0)
    result: np.ndarray = (total / count).reshape(grid, grid).astype(np.float32)
    return result
