"""The tool that downloads the weights of the tests once (tools/dev/fetch_test_weights.py)."""

from pathlib import Path

from continuous_learning.ml.catalog.components import Components
from tools.dev import fetch_test_weights


def test_each_pinned_file_is_a_variant_of_the_catalog():
    components = Components()
    for component_id, variant_id, name in fetch_test_weights.WEIGHTS:
        variant = components.get(component_id).variant(variant_id)
        assert variant.weights is not None and name.startswith("CL_TEST_")


def test_it_asks_the_checked_download_with_consent_and_prints_one_line_per_file(
    tmp_path, monkeypatch, capsys
):
    asked = []

    def fake(home, component, variant, consent, progress, cancelled):
        asked.append((home, component.id, variant.id, consent, cancelled()))
        progress(1, 2)
        return home / f"{component.id}.pth"

    monkeypatch.setattr(fetch_test_weights, "ensure_weights", fake)
    assert fetch_test_weights.main([str(tmp_path)]) == 0
    home = Path(tmp_path).resolve()
    assert asked == [(home, "maskrcnn", "r50fpn", True, False)]
    assert capsys.readouterr().out.splitlines() == [f"CL_TEST_MASKRCNN={home / 'maskrcnn.pth'}"]


def test_a_variant_without_weights_prints_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(fetch_test_weights, "ensure_weights", lambda *_: None)
    assert fetch_test_weights.fetch(tmp_path, Components()) == []
