"""The weights state of the variants of the families, kept between two reads of the catalogue."""

import os
import time
from dataclasses import replace

from continuous_learning.ml.catalog.code import CODE_FOLDER
from continuous_learning.ml.catalog.components import Components
from continuous_learning.ml.catalog.families import Families
from continuous_learning.ml.catalog.weights import SETTLED_NS, WEIGHTS_FOLDER
from continuous_learning.ml.catalog.weights_states import WeightsStates, disk_key, family_variants

SETTLED_S = 2 * SETTLED_NS / 1e9


def settled_folders(root):
    """Make the weights and the code folders, both changed long enough ago to be trusted."""
    past = time.time() - SETTLED_S
    for folder in (WEIGHTS_FOLDER, CODE_FOLDER):
        (root / folder).mkdir(parents=True)
        os.utime(root / folder, (past, past))


def test_the_disk_key_is_the_stamps_of_the_settled_folders(tmp_path):
    assert disk_key(tmp_path) == (None, None)
    settled_folders(tmp_path)
    weights, code = disk_key(tmp_path)
    assert weights is not None and code is not None
    (tmp_path / WEIGHTS_FOLDER / "new.pt").write_bytes(b"1")
    assert disk_key(tmp_path) is None  # just changed: read again until it settles


def test_the_kept_variants_last_until_a_job_ends_a_folder_changes_or_the_catalogue_changes(tmp_path):
    settled_folders(tmp_path)
    states, components = WeightsStates(), Components()
    kept = states.read(tmp_path, components)
    kept["family"] = ("kept", [])
    assert states.read(tmp_path, components) is kept
    assert states.read(tmp_path, Components()) is not kept
    kept = states.read(tmp_path, components)
    states.forget()
    assert states.read(tmp_path, components) is not kept
    kept = states.read(tmp_path, components)
    past = time.time() - SETTLED_S * 1.5
    os.utime(tmp_path / CODE_FOLDER, (past, past))
    assert states.read(tmp_path, components) is not kept


def test_nothing_is_kept_while_a_folder_has_not_settled(tmp_path):
    (tmp_path / WEIGHTS_FOLDER).mkdir(parents=True)
    states, components = WeightsStates(), Components()
    kept = states.read(tmp_path, components)
    kept["family"] = ("kept", [])
    assert states.read(tmp_path, components) == {}


def test_a_family_is_described_once_and_again_when_its_manifest_was_read_again():
    family = Families().select(None)[0]
    described = []
    kept = {}
    first = family_variants(kept, family, lambda item: described.append(item) or [{"id": "a"}])
    again = family_variants(kept, family, lambda item: described.append(item) or [{"id": "b"}])
    assert first is again and described == [family]
    reread = replace(family)
    assert family_variants(kept, reread, lambda item: [{"id": "c"}]) == [{"id": "c"}]
