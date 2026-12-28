"""Tests of core.errors."""

import inspect
import re
from types import ModuleType

import pytest

from continuous_learning.core import (
    errors,
    errors_archive,
    errors_data,
    errors_install,
    errors_jobs,
    errors_labels,
    errors_ml,
    errors_projects,
)
from continuous_learning.core.errors import AppError, FieldError, choose_plurals, message, texts
from continuous_learning.data.export.plan import EXPORT_DATASET
from continuous_learning.data.importing.jobs import IMPORT_IMAGES
from continuous_learning.ml.core.train_run import PREDICT, TRAIN
from continuous_learning.ml.embeddings.embed import EMBED
from continuous_learning.ml.learning.learn import LEARN
from continuous_learning.ml.versions.model_export import EXPORT
from continuous_learning.ml.versions.promote import APPLY

ERROR_MODULES = (
    errors_archive,
    errors_data,
    errors_install,
    errors_jobs,
    errors_labels,
    errors_ml,
    errors_projects,
)


def test_texts_give_a_copy_of_all_the_texts_of_a_language():
    pt = texts("pt")
    assert pt["ui.close"] == "Fechar" and pt["error.not_found"]
    pt["ui.close"] = "changed"
    assert texts("pt")["ui.close"] == "Fechar"  # the shared map is not touched
    assert texts("xx") == texts("en")  # an unknown language falls back to the default


def test_message_fills_the_placeholders_in_each_language():
    assert "8124" in message("server_not_listening", {"port": 8124}, "pt")
    assert "danificado" in message("damaged_file", {"path": "a.json"}, "pt")
    assert "a.json" not in message("damaged_file", {"path": "a.json"}, "en")


def test_message_keeps_a_missing_placeholder_as_written():
    assert "{port}" in message("server_not_listening", {}, "en")


def test_message_falls_back_to_english_for_another_language():
    assert message("disk_full", {"path": "x"}, "fr") == message("disk_full", {"path": "x"}, "en")
    assert message("unsupported_format_version", {"found": 1, "supported": 2}, "fr") == message(
        "unsupported_format_version", {"found": 1, "supported": 2}, "en"
    )


def test_unregistered_code_gives_the_generic_text_with_the_code():
    assert "mystery" in message("mystery", None, "en")
    assert "mystery" in message("mystery", None, "pt")


def test_app_error_carries_code_and_params():
    error = AppError("invalid_port", {"value": "x"})
    assert error.code == "invalid_port"
    assert error.params == {"value": "x"}
    assert "“x”" in str(error)
    assert "porta" in error.translate("pt")


def test_label_errors_carry_the_current_label_and_translate():
    current = {"rev": 4, "state": "labeled"}
    conflict = errors_labels.LabelConflict("a1", 2, current)
    assert conflict.code == "label_conflict"
    assert conflict.params == {"image": "a1", "rev": 2, "current_rev": 4, "current": current}
    assert "4" in conflict.translate("pt") and "revision 4" in conflict.translate("en")
    assert errors_labels.LabelProtected("a1", "human").code == "label_protected"
    assert errors_labels.NoReference("a1").code == "no_reference"
    assert errors_labels.InvalidProvenance("model", "human").code == "invalid_provenance"


@pytest.mark.parametrize("lang", errors.LANGUAGES)
def test_every_code_has_a_text_without_unfilled_markers(lang):
    for code in errors.ERROR_CODES - {errors.UNKNOWN_CODE}:
        assert not message(code, None, lang).startswith("Erro inesperado")
        assert not message(code, None, lang).startswith("Unexpected error")


def test_image_refusal_takes_only_its_own_codes():
    refused = errors_data.ImageRefused("empty_file")
    assert refused.code == "empty_file" and "0 bytes" in str(refused)
    with pytest.raises(ValueError, match="disk_full"):
        errors_data.ImageRefused("disk_full")


def test_the_reason_a_project_is_busy_is_put_in_words_and_no_id_is_shown():
    params = {"project": "Flores", "project_id": "p0019", "reason": "import"}
    pt = message("project_busy", params, "pt")
    assert "Flores" in pt and "importa" in pt and "p0019" not in pt and "(import)" not in pt
    en = message("project_busy", {**params, "reason": "import, export"}, "en")
    assert "an import is running, an export is running" in en and "p0019" not in en
    assert "job j1" in message("project_busy", {**params, "reason": "job j1"}, "en")  # no text: kept


def test_two_reasons_with_the_same_words_are_said_once():
    params = {"project": "Flores", "project_id": "p0019", "reason": "import, import_images"}
    pt = message("project_busy", params, "pt")
    assert pt.count("importação em andamento") == 1


def test_a_running_job_is_put_in_words_in_the_busy_message():
    params = {"project": "Flores", "project_id": "p0019", "reason": "ml_train"}
    en = message("project_busy", params, "en")
    assert "a training is running" in en and "ml_train" not in en and "j0" not in en
    assert "treinamento" in message("project_busy", params, "pt")


def test_every_kind_of_job_has_a_text_for_the_reason_a_project_is_busy():
    kinds = (IMPORT_IMAGES, EXPORT_DATASET, EMBED, TRAIN, PREDICT, LEARN, EXPORT, APPLY)
    for lang in ("pt", "en"):
        words = texts(lang)
        for kind in kinds:
            assert f"ui.reason.{kind}" in words


def test_errors_about_something_that_is_gone_do_not_show_internal_ids():
    for lang in ("pt", "en"):
        for code, params in (
            ("project_not_found", {"project": "p0019"}),
            ("class_not_found", {"project": "p0019", "class": "c004"}),
            ("image_not_found", {"image": "0123456789abcdef"}),
            ("invalid_class_order", {"project": "p0019"}),
            ("job_not_found", {"job": "j0007"}),
            ("job_finished", {"job": "j0007"}),
            ("label_protected", {"image": "0123456789abcdef", "source": "human"}),
            ("label_conflict", {"image": "0123456789abcdef", "rev": 1, "current_rev": 2}),
        ):
            text = message(code, params, lang)
            assert not any(token in text for token in ("p0019", "c004", "0123456789abcdef", "j0007", "human"))


@pytest.mark.parametrize("lang", ["en", "pt"])
def test_type_not_available_names_the_type_and_the_ones_that_work_and_promises_nothing(lang):
    text = message("type_not_available", {"type": "anomaly", "available": "classification"}, lang)
    assert "anomaly" in text and "classification" in text
    assert not any(word in text.lower() for word in ("later", "release", "yet", "ainda", "futura"))


@pytest.mark.parametrize("lang", ["en", "pt"])
def test_an_unknown_type_is_named_unknown_with_the_known_ones(lang):
    text = message("type_unknown", {"type": "nope", "available": "classification, detection"}, lang)
    assert "nope" in text and "classification, detection" in text
    assert "This action" not in text and "Esta ação" not in text


@pytest.mark.parametrize(
    ("lang", "words"), [("en", ("Trash", "Settings")), ("pt", ("Lixeira", "Configurações"))]
)
def test_a_missing_project_or_type_says_where_to_find_or_add_it(lang, words):
    project = message("project_not_found", {"project": "p0001"}, lang)
    kind = message("type_not_found", {"type": "detection"}, lang)
    assert words[0] in project and words[1] in kind and "detection" in kind
    assert not any(guess in project + kind for guess in ("may have been", "pode ter sido"))


@pytest.mark.parametrize("lang", ["en", "pt"])
def test_a_missing_image_does_not_claim_that_no_project_has_it(lang):
    text = message("image_not_found", {"image": "0123456789abcdef"}, lang)
    assert not any(words in text for words in ("any project", "nenhum projeto"))


def test_public_params_drop_paths_and_failure_texts_but_keep_the_rest():
    params = {"path": "C:/data/x.json", "parent": "C:/data", "stderr": "log", "message": "boom", "found": 3}
    assert errors.public_params("unsupported_format_version", params) == {"found": 3}
    assert errors.public_params("project_busy", {"project": "p1", "reason": "import"}) == {
        "project": "p1",
        "reason": "import",
    }
    assert errors.public_params("weights_download_failed", {"component": "c", "reason": "C:/tmp/x"}) == {
        "component": "c"
    }


def test_choose_plurals_writes_the_one_form_only_for_a_count_of_one():
    text = "{n} {n:image|images}"
    assert choose_plurals(text, {"n": 1}) == "{n} image"
    assert choose_plurals(text, {"n": 0}) == "{n} images"
    assert choose_plurals(text, {"n": "1.234"}) == "{n} images"
    assert choose_plurals(text, {}) == "{n} images"


def test_choose_plurals_keeps_the_placeholders_inside_a_form():
    text = "{total:The only image|All {total} images}"
    assert choose_plurals(text, {"total": 3}) == "All {total} images"


def test_message_reads_one_image_in_the_singular():
    assert "1 image." not in message("type_has_labels", {"type": "x", "count": 2})
    assert "on 1 image." in message("type_has_labels", {"type": "x", "count": 1})
    assert "em 1 imagem." in message("type_has_labels", {"type": "x", "count": 1}, "pt")


@pytest.mark.parametrize("lang", ["en", "pt"])
def test_an_error_on_screen_names_no_internal_detail(lang):
    # what happened and what to do; the details stay in the log and in the params
    for code in ("worker_crashed", "worker_timeout", "worker_protocol", "damaged_file", "workspace_in_use"):
        text = message(code, {"exit_code": 9, "seconds": 30, "reason": "x", "pid": 42, "host": "h"}, lang)
        assert not any(
            word in text for word in ("worker", "JSON", "42", "CONTINUOUS_LEARNING_HOME", "protoc")
        )


def test_a_value_given_per_language_is_written_in_the_language_of_the_message():
    params = {"family": "ano-dinomaly", "field": "steps", "family_name": {"pt": "Dinomaly", "en": "Dinomaly"}}
    params["field_name"] = {"pt": "Passos de treino", "en": "Training steps"}
    assert "Training steps" in message("family_params_invalid", params, "en")
    pt = message("family_params_invalid", params, "pt")
    assert "Passos de treino" in pt and "ano-dinomaly" not in pt


@pytest.mark.parametrize("module", ERROR_MODULES, ids=lambda module: module.__name__.rsplit(".", 1)[-1])
def test_every_error_module_defines_app_errors_whose_codes_have_texts_in_both_languages(module: ModuleType):
    classes = [
        item for _, item in inspect.getmembers(module, inspect.isclass) if item.__module__ == module.__name__
    ]
    assert classes and all(issubclass(item, AppError) for item in classes)
    codes = re.findall(r'super\(\).__init__\(\s*"([a-z_]+)"', inspect.getsource(module))
    assert codes
    for lang in ("pt", "en"):
        assert all(f"error.{code}" in texts(lang) for code in codes)


def test_a_field_error_names_the_field_and_the_reason():
    error = FieldError("licence.kind", "unknown kind")
    assert (error.field, error.reason) == ("licence.kind", "unknown kind")
    assert str(error) == "licence.kind: unknown kind"
