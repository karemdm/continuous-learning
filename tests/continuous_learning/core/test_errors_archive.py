from continuous_learning.core import errors_archive as module


def test_every_class_of_the_module_is_an_app_error(check_error_classes):
    check_error_classes(module)


def test_every_code_of_the_module_has_a_text_in_both_languages(check_error_codes):
    check_error_codes(module)
