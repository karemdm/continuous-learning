from tests.continuous_learning.web.page_helpers import read_static


def test_zero_takes_the_plural_form_of_a_count_in_both_languages():
    # pt-BR puts 0 with one, so the task line read "0 imagem · 0 task"
    script = read_static("js", "shell", "i18n.js")
    assert 'count === 0 ? "other" : plurals.select(count)' in script


def test_a_text_chooses_its_words_inline_by_a_count():
    # "{n} {n:image|images}" reads "1 image"; zero takes the plural, as in the plural keys
    script = read_static("js", "shell", "i18n.js")
    assert "choosePlurals(texts[textKey] ?? key, params)" in script
    assert 'count !== 0 && plurals.select(count) === "one" ? one : other' in script


def test_a_count_already_written_with_separators_still_picks_the_plural_key():
    # a count passed as "20" or "1,234" must read the .one or .other text, never show the bare key
    script = read_static("js", "shell", "i18n.js")
    assert '"count" in params ? countOf(params.count) : Number.NaN' in script
    assert "Number.isNaN(count) ? key : pluralKey(key, count)" in script
