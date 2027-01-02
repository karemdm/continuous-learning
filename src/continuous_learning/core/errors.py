"""Application errors: a stable code plus parameters, translated by the UI.

Every error the user can see has a ``code`` and ``params``; the API returns them as ``{detail, code, params}``
and the texts live in ``i18n/pt.json`` and ``i18n/en.json`` under ``error.<code>``.
"""

import json
import logging
import re
from collections.abc import Mapping
from functools import lru_cache, partial
from importlib import resources
from typing import Any

LOGGER = logging.getLogger(__name__)

LANGUAGES: tuple[str, ...] = ("pt", "en")

DEFAULT_LANGUAGE = "en"

UNKNOWN_CODE = "unknown"

# Values for the placeholders of a text. A value may also be JSON (a dict or a list) that only the interface
# reads, like the current label inside ``label_conflict``; the texts use plain values only.
Params = dict[str, Any]

# Values that may hold a path of the file system or the text of a failure (an exception, the last lines of a
# worker): they go to the log only, never to a response, a job or a text of the interface.
PRIVATE_PARAMS: frozenset[str] = frozenset({"path", "parent", "stderr", "message"})

# Codes whose ``reason`` is the text of a failure, so private too (elsewhere it is a word like ``import``).
PRIVATE_REASON_CODES: frozenset[str] = frozenset(
    {
        "ml_python_unavailable",
        "weights_download_failed",
        "example_download_failed",
        "extra_install_failed",
        "extra_install_offline",
        "extra_install_git_missing",
        "extra_install_disk_full",
        "extra_install_timeout",
    }
)


def private_keys(code: str, params: Params) -> list[str]:
    """Name the values of an error that must not reach the interface.

    Args:
        code: the error code.
        params: the values of the error.

    Returns:
        The names in ``params`` that are private for the code, in the order of ``params``.
    """
    return [
        name
        for name in params
        if name in PRIVATE_PARAMS or (name == "reason" and code in PRIVATE_REASON_CODES)
    ]


def public_params(code: str, params: Params) -> Params:
    """Drop the private values of an error (paths and failure texts).

    Args:
        code: the error code.
        params: the values of the error.

    Returns:
        A copy of ``params`` without the names ``private_keys`` gives.
    """
    hidden = set(private_keys(code, params))
    return {name: value for name, value in params.items() if name not in hidden}


# An inline choice of words by a count: ``{name:one form|other form}``, a form may hold ``{placeholders}``
# (as ``shell/i18n.js`` reads it).
_PLURAL_CHOICE = re.compile(r"\{(\w+):((?:[^{}|]|\{\w+\})*)\|((?:[^{}|]|\{\w+\})*)\}")


class _SafeParams(dict[str, Any]):
    """Keeps an unknown ``{placeholder}`` as written instead of failing."""

    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


@lru_cache(maxsize=len(LANGUAGES))
def _texts(lang: str) -> dict[str, str]:
    """Read the texts of one language from the package data.

    Args:
        lang: a language in ``LANGUAGES``.

    Returns:
        The map of text key to text.
    """
    raw = (
        resources.files("continuous_learning")
        .joinpath("i18n")
        .joinpath(f"{lang}.json")
        .read_text(encoding="utf-8")
    )
    texts: dict[str, str] = json.loads(raw)
    return texts


def texts(lang: str) -> dict[str, str]:
    """Give all the texts of the interface in one language (errors, areas and screens).

    Args:
        lang: ``pt`` or ``en``; any other value falls back to the default language.

    Returns:
        A copy of the map of text key to text.
    """
    return dict(_texts(lang if lang in LANGUAGES else DEFAULT_LANGUAGE))


def _reason_text(texts: dict[str, str], reason: str) -> str:
    """Translate why a project is busy (``import``, ``export``), keeping any reason without a text as it is.

    Args:
        texts: the texts of one language.
        reason: the reasons joined by a comma, as ``Projects.busy_reason`` gives them.

    Returns:
        The reasons in words (``ui.reason.<name>`` texts), each text once, joined by a comma.
    """
    words = (texts.get(f"ui.reason.{part}", part) for part in reason.split(", "))
    return ", ".join(dict.fromkeys(words))


def _in_language(value: Any, lang: str) -> Any:
    """Pick the text of one language from a value given per language (``{"pt": ..., "en": ...}``).

    Args:
        value: a value of the params.
        lang: ``pt`` or ``en``.

    Returns:
        The text in ``lang`` (else in English) for a value per language; any other value as it is.
    """
    if isinstance(value, Mapping) and DEFAULT_LANGUAGE in value:
        return value.get(lang) or value[DEFAULT_LANGUAGE]
    return value


def _count_of(value: Any) -> float | None:
    """Read a value of the params as a count.

    Args:
        value: the value of a placeholder: a number, or a whole number written as text.

    Returns:
        The count, or ``None`` when the value is not a count.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return value
    digits = re.sub(r"[\s.,]", "", str(value))
    return int(digits) if digits.isdigit() else None


def _plural_form(params: Params, match: re.Match[str]) -> str:
    """Give the form of one inline choice.

    Args:
        params: the values of the placeholders.
        match: a ``{name:one|other}`` choice.

    Returns:
        The one form for a count of exactly 1, else the other form (also without a value).
    """
    name, one, other = match.groups()
    return one if name in params and _count_of(params[name]) == 1 else other


def choose_plurals(template: str, params: Params) -> str:
    """Write the inline ``{name:one|other}`` choices of a text by the counts in ``params``.

    Args:
        template: the text of one language.
        params: the values of the placeholders.

    Returns:
        The text with each choice replaced by its form.
    """
    return _PLURAL_CHOICE.sub(partial(_plural_form, params), template)


def message(code: str, params: Params | None = None, lang: str = DEFAULT_LANGUAGE) -> str:
    """Translate an error code.

    Args:
        code: the error code.
        params: values for the ``{param}`` placeholders of the text.
        lang: ``pt`` or ``en``; any other value falls back to the default language.

    Returns:
        The text; an unregistered code gives the generic text of the code ``unknown``.
    """
    texts = _texts(lang if lang in LANGUAGES else DEFAULT_LANGUAGE)
    values = _SafeParams({name: _in_language(value, lang) for name, value in (params or {}).items()})
    if isinstance(values.get("reason"), str):
        values["reason"] = _reason_text(texts, values["reason"])
    template = texts.get(f"error.{code}")
    if template is None:
        template = texts[f"error.{UNKNOWN_CODE}"]
        values["code"] = code
    return choose_plurals(template, values).format_map(values)


class FieldError(Exception):
    """Base of the errors of a file that breaks its contract, at one field (never shown to the user as is).

    Args:
        field: the field at fault (``licence.kind``, ``params.dim.default``...).
        reason: what is wrong, in English.
    """

    def __init__(self, field: str, reason: str) -> None:
        super().__init__(f"{field}: {reason}")
        self.field = field
        self.reason = reason


class AppError(Exception):
    """Base of the errors shown to the user.

    Attributes:
        code: the stable error code.
        params: the values the text of the code needs.
        resumable: a job that ends with this error keeps its run folder and may be resumed once the person
            fixed the cause (a file put back in its place); False for most errors.
    """

    resumable: bool = False

    def __init__(self, code: str, params: Params | None = None) -> None:
        self.code = code
        self.params: Params = dict(params or {})
        hidden = private_keys(code, self.params)
        if hidden:
            LOGGER.warning("%s: %s", code, "; ".join(f"{name}={self.params[name]}" for name in hidden))
        super().__init__(message(code, self.params))

    @property
    def public_params(self) -> Params:
        """The values of this error that may be shown: ``params`` without paths and failure texts."""
        return public_params(self.code, self.params)

    def translate(self, lang: str = DEFAULT_LANGUAGE) -> str:
        """Translate this error.

        Args:
            lang: ``pt`` or ``en``.

        Returns:
            The text of the error in that language.
        """
        return message(self.code, self.params, lang)


# Why a file of an import is refused (they appear in the import report, not as an HTTP failure).
IMAGE_REFUSAL_CODES: frozenset[str] = frozenset(
    {
        "empty_file",
        "unsupported_type",
        "not_an_image",
        "corrupted_image",
        "truncated_image",
        "image_too_large",
        "unreadable_file",
    }
)

# Codes of the ML plumbing (workers, devices, families). A worker may report any of them in an ``error`` line.
ML_ERROR_CODES: frozenset[str] = frozenset(
    {
        "worker_crashed",
        "worker_timeout",
        "worker_stalled",
        "worker_time_limit",
        "worker_out_of_memory",
        "worker_out_of_gpu_memory",
        "worker_protocol",
        "worker_protocol_mismatch",
        "worker_error",
        "worker_operation_unknown",
        "device_unavailable",
        "ml_python_unavailable",
        "family_not_found",
        "family_not_installed",
        "family_device_not_supported",
        "family_requires_gpu",
        "family_licence_gate",
        "family_params_invalid",
        "family_param_out_of_range",
        "component_not_found",
        "component_not_installed",
        "weights_consent_required",
        "weights_download_failed",
        "weights_checksum_mismatch",
        "family_not_trainable",
        "epochs_need_finetune",
        "family_not_memory",
        "derived_source_missing",
        "export_not_installed",
        "install_consent_required",
        "extra_install_unavailable",
        "extra_install_failed",
        "extra_install_offline",
        "extra_install_git_missing",
        "extra_install_disk_full",
        "extra_install_timeout",
        "ml_env_busy",
        "ml_env_create_consent_required",
        "ml_env_rebuild_consent_required",
        "ml_env_delete_consent_required",
        "ml_env_create_failed",
        "ml_env_damaged",
        "ml_env_external",
        "uninstall_consent_required",
        "extra_in_use",
        "extra_uninstall_failed",
        "sam_not_prepared",
        "sam_decode_failed",
    }
)

# Every code that can be raised; the i18n parity test requires a text in each language for all of them.
ERROR_CODES: frozenset[str] = frozenset(
    {
        UNKNOWN_CODE,
        "damaged_file",
        "unsupported_format_version",
        "write_failed",
        "disk_full",
        "disk_space_low",
        "invalid_port",
        "invalid_language",
        "invalid_log_level",
        "invalid_workspace",
        "workspace_in_use",
        "port_in_use",
        "app_already_running",
        "serve_starting",
        "serve_ready",
        "app_open_on_other_port",
        "server_not_listening",
        "server_on_other_port",
        "server_on_other_host",
        "server_other_workspace",
        "server_not_running",
        "server_lost",
        "job_needs_server",
        "project_not_found",
        "project_busy",
        "trash_copy_not_found",
        "project_in_list",
        "template_not_found",
        "template_name_taken",
        "import_in_progress",
        "type_not_available",
        "multi_label_needs_classification",
        "type_unknown",
        "type_not_found",
        "type_not_in_project",
        "type_choice_needed",
        "type_exists",
        "type_required",
        "type_last",
        "type_has_labels",
        "type_not_empty",
        "name_empty",
        "name_too_long",
        "text_too_long",
        "name_taken",
        "name_invalid",
        "hidden_character",
        "class_not_found",
        "class_in_use",
        "class_reserved",
        "label_conflict",
        "label_protected",
        "no_reference",
        "not_reservable",
        "last_example",
        "invalid_provenance",
        "box_invalid",
        "box_degenerate",
        "box_outside",
        "box_file_not_readable",
        "box_file_unsafe",
        "box_file_unsupported",
        "box_format_unknown",
        "track_file_incomplete",
        "track_file_too_large",
        "track_video_not_found",
        "track_video_frames",
        "track_video_ambiguous",
        "box_import_empty",
        "shapes_not_found",
        "shape_needs_file",
        "shape_needs_folder",
        "absent_has_boxes",
        "shape_invalid",
        "shape_degenerate",
        "mask_invalid",
        "mask_too_large",
        "absent_has_shapes",
        "not_multi_label",
        "invalid_color",
        "invalid_class_order",
        "host_not_allowed",
        "origin_not_allowed",
        "request_too_large",
        "too_many_files",
        "too_many_fields",
        "form_part_too_large",
        "invalid_request",
        "image_not_found",
        "image_file_missing",
        "folder_not_found",
        "folder_has_no_image",
        "folder_not_absolute",
        "folder_not_readable",
        "path_unreachable",
        "folder_is_system",
        "folder_is_drive_root",
        "folder_name_invalid",
        "folder_exists",
        "file_not_found",
        "file_not_readable",
        "video_extra_missing",
        "video_type_unsupported",
        "video_not_readable",
        "video_range_empty",
        "video_range_reversed",
        "video_missing",
        "table_not_readable",
        "csv_not_text",
        "column_missing",
        "csv_too_few_columns",
        "export_folder_not_empty",
        "path_inside_workspace",
        "export_folder_not_writable",
        "export_path_too_long",
        "export_name_end",
        "export_write_failed",
        "export_parent_not_found",
        "nothing_to_export",
        "export_no_video",
        "export_video_needed",
        "export_video_unknown",
        "no_results_to_export",
        "archive_exists",
        "archive_folder_not_found",
        "archive_invalid",
        "archive_newer_format",
        "archive_damaged",
        "archive_file_too_large",
        "tag_name_empty",
        "tag_name_too_long",
        "tag_name_separator",
        "tag_not_found",
        "flag_note_too_long",
        "note_empty",
        "note_too_long",
        "note_not_found",
        "view_name_empty",
        "view_name_too_long",
        "view_name_taken",
        "view_not_found",
        "export_output_format",
        "export_format_type",
        "export_option_type",
        "split_shares",
        "training_set_format",
        "version_data_missing",
        "job_not_found",
        "job_finished",
        "job_active",
        "job_not_resumable",
        "job_twin_active",
        "task_not_found",
        "task_job_not_found",
        "task_name_empty",
        "task_name_too_long",
        "task_name_taken",
        "job_size_invalid",
        "task_closed",
        "task_not_empty_confirm",
        "job_not_empty_confirm",
        "interrupted",
        "not_enough_examples",
        "nothing_new",
        "detection_version_missing",
        "detection_classes_missing",
        "not_enough_normal",
        "no_anomaly_map",
        "no_measure_overlay",
        "no_suggestion",
        "no_likely_suggestion",
        "suggestion_changed",
        "sample_changed",
        "nothing_to_undo",
        "model_not_found",
        "region_not_found",
        "model_not_current",
        "no_current_version",
        "no_version_yet",
        "model_is_current",
        "model_in_use",
        "suggestions_not_orphaned",
        "cache_busy",
        "cache_not_clearable",
        "model_not_predictable",
        "model_not_exportable",
        "model_files_missing",
        "family_not_exportable",
        "anomaly_not_exportable",
        "multi_label_not_exportable",
        "export_check_failed",
        "models_not_comparable",
        "errors_not_available",
        "groups_not_available",
        "coverage_not_available",
        "likely_level_not_on_curve",
        "family_not_of_type",
        "run_not_found",
        "run_not_deletable",
        "example_not_found",
        "example_consent_required",
        "example_not_downloaded",
        "example_download_failed",
        "example_invalid",
        *ML_ERROR_CODES,
        *IMAGE_REFUSAL_CODES,
        "not_found",
        "method_not_allowed",
    }
)
