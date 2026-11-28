from pathlib import Path

import pytest

from continuous_learning import errors
from continuous_learning.errors import AppError, DamagedFile, message, texts


def test_texts_give_a_copy_of_all_the_texts_of_a_language():
    pt = texts("pt")
    assert pt["ui.close"] == "Fechar" and pt["error.not_found"]
    pt["ui.close"] = "changed"
    assert texts("pt")["ui.close"] == "Fechar"  # the shared map is not touched
    assert texts("xx") == texts("en")  # an unknown language falls back to the default


def test_message_fills_the_placeholders_in_each_language():
    assert "a.json" in message("damaged_file", {"path": "a.json"}, "en")
    assert "danificado" in message("damaged_file", {"path": "a.json"}, "pt")


def test_message_keeps_a_missing_placeholder_as_written():
    assert "{path}" in message("damaged_file", {}, "en")


def test_message_falls_back_to_english_for_another_language():
    assert message("disk_full", {"path": "x"}, "fr") == message("disk_full", {"path": "x"}, "en")


def test_unregistered_code_gives_the_generic_text_with_the_code():
    assert "mystery" in message("mystery", None, "en")
    assert "mystery" in message("mystery", None, "pt")


def test_app_error_carries_code_and_params():
    error = AppError("invalid_port", {"value": "x"})
    assert error.code == "invalid_port"
    assert error.params == {"value": "x"}
    assert '"x"' in str(error)
    assert "porta" in error.translate("pt")


def test_specific_errors_use_registered_codes():
    path = Path("a.json")
    raised = [
        DamagedFile(path),
        errors.UnsupportedFormatVersion(path, 3, 2),
        errors.WriteFailed(path),
        errors.DiskFull(path),
        errors.InvalidPort("0"),
        errors.InvalidLanguage("fr"),
        errors.InvalidWorkspace(""),
    ]
    assert {error.code for error in raised} <= errors.ERROR_CODES
    assert raised[1].params == {"path": str(path), "found": 3, "supported": 2}
    assert raised[5].params["allowed"] == "pt, en"


def test_label_errors_carry_the_current_label_and_translate():
    current = {"rev": 4, "state": "labeled"}
    conflict = errors.LabelConflict("a1", 2, current)
    assert conflict.code == "label_conflict"
    assert conflict.params == {"image": "a1", "rev": 2, "current_rev": 4, "current": current}
    assert "4" in conflict.translate("pt") and "revision 4" in conflict.translate("en")
    assert errors.LabelProtected("a1", "human").code == "label_protected"
    assert errors.InvalidProvenance("model", "human").code == "invalid_provenance"


@pytest.mark.parametrize("lang", errors.LANGUAGES)
def test_every_code_has_a_text_without_unfilled_markers(lang):
    for code in errors.ERROR_CODES - {errors.UNKNOWN_CODE}:
        assert not message(code, None, lang).startswith("Erro inesperado")
        assert not message(code, None, lang).startswith("Unexpected error")


def test_image_refusal_takes_only_its_own_codes():
    refused = errors.ImageRefused("empty_file")
    assert refused.code == "empty_file" and "0 bytes" in str(refused)
    with pytest.raises(ValueError, match="disk_full"):
        errors.ImageRefused("disk_full")
