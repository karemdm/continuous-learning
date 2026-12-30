"""Helpers of the tests of ml.versions."""

from continuous_learning.ml.versions.models import model_files, version_dir, write_card


def write_card_with_files(project_dir, number, card):
    """Write the card of a version and an empty file for each file of its model, as a learning leaves them."""
    write_card(project_dir, number, card)
    for name in model_files(card):
        path = version_dir(project_dir, number) / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"")
