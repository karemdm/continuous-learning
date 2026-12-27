"""Shared helpers of the text search tests: the backbone the towers are chosen for."""

from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.search.text_report import choose_backbone
from continuous_learning.ml.search.towers import default_towers


def backbone(name="pe"):
    return choose_backbone(Components(), default_towers(), name, None, "cpu")
