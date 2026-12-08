from pathlib import Path
from types import SimpleNamespace

from continuous_learning.ml.detection.detect_inputs import keep_sam_cache, keep_source_cache


def test_a_choice_with_no_segmenter_leaves_the_sam_cache_alone(tmp_path: Path):
    keep_sam_cache(tmp_path, SimpleNamespace(parts=[]), ["a" * 16])
    assert not any(tmp_path.iterdir())


def test_a_choice_with_no_source_leaves_the_patch_cache_alone(tmp_path: Path):
    keep_source_cache(tmp_path, tmp_path, SimpleNamespace(source=None))
    assert not any(tmp_path.iterdir())
