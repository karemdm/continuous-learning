from continuous_learning.labeling.classes.constants import ROLE_UNLABELED
from continuous_learning.labeling.classes.summaries import is_image_id, is_labeled, is_settled, role_of


def test_an_image_id_is_sixteen_lower_case_hex_digits():
    assert is_image_id("a1b2c3d4e5f60718")
    assert not is_image_id("A1B2C3D4E5F60718")
    assert not is_image_id("../a1b2c3d4e5f6")


def test_an_image_without_a_label_file_is_unlabeled_and_not_settled():
    assert not is_labeled(None)
    assert not is_settled(None)
    assert role_of(None) == ROLE_UNLABELED
