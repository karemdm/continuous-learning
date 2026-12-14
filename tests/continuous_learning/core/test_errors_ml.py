from continuous_learning.core import errors_ml as module
from continuous_learning.core.errors import message
from continuous_learning.core.errors_ml import GroupsNotAvailable, ModelNotCurrent


def test_every_class_of_the_module_is_an_app_error(check_error_classes):
    check_error_classes(module)


def test_every_code_of_the_module_has_a_text_in_both_languages(check_error_codes):
    check_error_codes(module)


def test_a_version_that_is_not_current_names_the_current_one_only_when_there_is_one():
    other = ModelNotCurrent(2, 3)
    assert (other.code, other.params) == ("model_not_current", {"model": 2, "current": 3})
    assert "m3" in message(other.code, other.params, "en")
    none = ModelNotCurrent(2, None)
    assert (none.code, none.params) == ("no_current_version", {"model": 2})
    for lang in ("pt", "en"):
        assert "None" not in message(none.code, none.params, lang)


def test_a_measure_that_cannot_be_split_names_the_version_in_both_languages():
    refused = GroupsNotAvailable(4, "size")
    assert (refused.code, refused.params) == ("groups_not_available", {"model": 4, "reason": "size"})
    for lang in ("pt", "en"):
        assert "m4" in message(refused.code, refused.params, lang)
