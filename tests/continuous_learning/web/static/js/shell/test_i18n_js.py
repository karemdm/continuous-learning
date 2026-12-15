from tests.continuous_learning.web.page_helpers import read_static


def test_zero_takes_the_plural_form_of_a_count_in_both_languages():
    # issue #687: pt-BR puts 0 with one, so the task line read "0 imagem · 0 task"
    script = read_static("js", "shell", "i18n.js")
    assert 'count === 0 ? "other" : plurals.select(count)' in script
