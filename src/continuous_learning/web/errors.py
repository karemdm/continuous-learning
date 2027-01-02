"""The error contract of the API: every failure is ``{detail, code, params}``.

``code`` and ``params`` are stable and translated by the interface; ``detail`` is a ready text in the
language of the request (``Accept-Language``, falling back to the language of the settings). A traceback is
never sent: an unexpected failure is the generic code ``unknown`` and only the log has the details.
"""

import logging
import re
from collections.abc import Mapping
from http import HTTPStatus
from typing import Any, cast

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from continuous_learning.core.config import Settings
from continuous_learning.core.errors import LANGUAGES, UNKNOWN_CODE, AppError, Params, message, public_params
from continuous_learning.core.errors_labels import InvalidRequest

LOGGER = logging.getLogger(__name__)
CHOICE_ERRORS = frozenset({"literal_error", "enum"})  # a value outside a fixed list: the list is the hint
QUOTED = re.compile(r"'([^']*)'")

# HTTP status of each error code; a code that is not here is a server-side fault (500).
STATUS_BY_CODE: dict[str, int] = {
    "host_not_allowed": HTTPStatus.FORBIDDEN,
    "origin_not_allowed": HTTPStatus.FORBIDDEN,
    "request_too_large": HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
    "too_many_files": HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
    "too_many_fields": HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
    "form_part_too_large": HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
    "not_found": HTTPStatus.NOT_FOUND,
    "project_not_found": HTTPStatus.NOT_FOUND,
    "template_not_found": HTTPStatus.NOT_FOUND,
    "template_name_taken": HTTPStatus.CONFLICT,
    "class_not_found": HTTPStatus.NOT_FOUND,
    "type_not_found": HTTPStatus.NOT_FOUND,
    "image_not_found": HTTPStatus.NOT_FOUND,
    "image_file_missing": HTTPStatus.CONFLICT,
    "job_not_found": HTTPStatus.NOT_FOUND,
    "job_finished": HTTPStatus.CONFLICT,
    "job_active": HTTPStatus.CONFLICT,
    "job_not_resumable": HTTPStatus.CONFLICT,
    "job_twin_active": HTTPStatus.CONFLICT,
    "task_not_found": HTTPStatus.NOT_FOUND,
    "task_job_not_found": HTTPStatus.NOT_FOUND,
    "task_name_empty": HTTPStatus.UNPROCESSABLE_ENTITY,
    "task_name_too_long": HTTPStatus.UNPROCESSABLE_ENTITY,
    "tag_name_empty": HTTPStatus.UNPROCESSABLE_ENTITY,
    "tag_name_too_long": HTTPStatus.UNPROCESSABLE_ENTITY,
    "tag_name_separator": HTTPStatus.UNPROCESSABLE_ENTITY,
    "tag_not_found": HTTPStatus.NOT_FOUND,
    "flag_note_too_long": HTTPStatus.UNPROCESSABLE_ENTITY,
    "note_empty": HTTPStatus.UNPROCESSABLE_ENTITY,
    "note_too_long": HTTPStatus.UNPROCESSABLE_ENTITY,
    "note_not_found": HTTPStatus.NOT_FOUND,
    "view_name_empty": HTTPStatus.UNPROCESSABLE_ENTITY,
    "view_name_too_long": HTTPStatus.UNPROCESSABLE_ENTITY,
    "view_name_taken": HTTPStatus.CONFLICT,
    "view_not_found": HTTPStatus.NOT_FOUND,
    "task_name_taken": HTTPStatus.CONFLICT,
    "job_size_invalid": HTTPStatus.UNPROCESSABLE_ENTITY,
    "task_closed": HTTPStatus.CONFLICT,
    "task_not_empty_confirm": HTTPStatus.CONFLICT,
    "job_not_empty_confirm": HTTPStatus.CONFLICT,
    "folder_not_found": HTTPStatus.UNPROCESSABLE_ENTITY,
    "folder_not_absolute": HTTPStatus.UNPROCESSABLE_ENTITY,
    "folder_not_readable": HTTPStatus.UNPROCESSABLE_ENTITY,
    "path_unreachable": HTTPStatus.UNPROCESSABLE_ENTITY,
    "folder_is_system": HTTPStatus.CONFLICT,
    "folder_is_drive_root": HTTPStatus.CONFLICT,
    "folder_name_invalid": HTTPStatus.UNPROCESSABLE_ENTITY,
    "folder_exists": HTTPStatus.CONFLICT,
    "file_not_found": HTTPStatus.UNPROCESSABLE_ENTITY,
    "file_not_readable": HTTPStatus.UNPROCESSABLE_ENTITY,
    "video_extra_missing": HTTPStatus.CONFLICT,
    "video_type_unsupported": HTTPStatus.UNPROCESSABLE_ENTITY,
    "video_not_readable": HTTPStatus.UNPROCESSABLE_ENTITY,
    "video_range_empty": HTTPStatus.UNPROCESSABLE_ENTITY,
    "video_range_reversed": HTTPStatus.UNPROCESSABLE_ENTITY,
    "video_missing": HTTPStatus.UNPROCESSABLE_ENTITY,
    "table_not_readable": HTTPStatus.UNPROCESSABLE_ENTITY,
    "csv_not_text": HTTPStatus.UNPROCESSABLE_ENTITY,
    "box_file_not_readable": HTTPStatus.UNPROCESSABLE_ENTITY,
    "box_file_unsafe": HTTPStatus.UNPROCESSABLE_ENTITY,
    "box_file_unsupported": HTTPStatus.UNPROCESSABLE_ENTITY,
    "box_format_unknown": HTTPStatus.UNPROCESSABLE_ENTITY,
    "track_file_incomplete": HTTPStatus.UNPROCESSABLE_ENTITY,
    "track_file_too_large": HTTPStatus.UNPROCESSABLE_ENTITY,
    "track_video_not_found": HTTPStatus.UNPROCESSABLE_ENTITY,
    "track_video_frames": HTTPStatus.UNPROCESSABLE_ENTITY,
    "track_video_ambiguous": HTTPStatus.UNPROCESSABLE_ENTITY,
    "box_import_empty": HTTPStatus.UNPROCESSABLE_ENTITY,
    "shapes_not_found": HTTPStatus.UNPROCESSABLE_ENTITY,
    "shape_needs_file": HTTPStatus.UNPROCESSABLE_ENTITY,
    "shape_needs_folder": HTTPStatus.UNPROCESSABLE_ENTITY,
    "column_missing": HTTPStatus.UNPROCESSABLE_ENTITY,
    "csv_too_few_columns": HTTPStatus.UNPROCESSABLE_ENTITY,
    "export_folder_not_empty": HTTPStatus.CONFLICT,
    "path_inside_workspace": HTTPStatus.UNPROCESSABLE_ENTITY,
    "export_folder_not_writable": HTTPStatus.UNPROCESSABLE_ENTITY,
    "export_path_too_long": HTTPStatus.UNPROCESSABLE_ENTITY,
    "export_name_end": HTTPStatus.UNPROCESSABLE_ENTITY,
    "export_write_failed": HTTPStatus.SERVICE_UNAVAILABLE,
    "export_parent_not_found": HTTPStatus.UNPROCESSABLE_ENTITY,
    "nothing_to_export": HTTPStatus.UNPROCESSABLE_ENTITY,
    "export_no_video": HTTPStatus.UNPROCESSABLE_ENTITY,
    "export_video_needed": HTTPStatus.UNPROCESSABLE_ENTITY,
    "export_video_unknown": HTTPStatus.UNPROCESSABLE_ENTITY,
    "no_results_to_export": HTTPStatus.UNPROCESSABLE_ENTITY,
    "archive_exists": HTTPStatus.CONFLICT,
    "archive_folder_not_found": HTTPStatus.UNPROCESSABLE_ENTITY,
    "archive_invalid": HTTPStatus.UNPROCESSABLE_ENTITY,
    "archive_newer_format": HTTPStatus.UNPROCESSABLE_ENTITY,
    "archive_damaged": HTTPStatus.UNPROCESSABLE_ENTITY,
    "archive_file_too_large": HTTPStatus.UNPROCESSABLE_ENTITY,
    "export_output_format": HTTPStatus.UNPROCESSABLE_ENTITY,
    "export_format_type": HTTPStatus.UNPROCESSABLE_ENTITY,
    "export_option_type": HTTPStatus.UNPROCESSABLE_ENTITY,
    "split_shares": HTTPStatus.UNPROCESSABLE_ENTITY,
    "training_set_format": HTTPStatus.UNPROCESSABLE_ENTITY,
    "version_data_missing": HTTPStatus.UNPROCESSABLE_ENTITY,
    "method_not_allowed": HTTPStatus.METHOD_NOT_ALLOWED,
    "project_busy": HTTPStatus.CONFLICT,
    "cache_busy": HTTPStatus.CONFLICT,
    "trash_copy_not_found": HTTPStatus.NOT_FOUND,
    "project_in_list": HTTPStatus.CONFLICT,
    "cache_not_clearable": HTTPStatus.CONFLICT,
    "import_in_progress": HTTPStatus.CONFLICT,
    "name_taken": HTTPStatus.CONFLICT,
    "class_in_use": HTTPStatus.CONFLICT,
    "class_reserved": HTTPStatus.CONFLICT,
    "label_conflict": HTTPStatus.CONFLICT,
    "label_protected": HTTPStatus.CONFLICT,
    "no_reference": HTTPStatus.CONFLICT,
    "not_reservable": HTTPStatus.CONFLICT,
    "last_example": HTTPStatus.CONFLICT,
    "invalid_provenance": HTTPStatus.UNPROCESSABLE_ENTITY,
    "box_invalid": HTTPStatus.UNPROCESSABLE_ENTITY,
    "box_degenerate": HTTPStatus.UNPROCESSABLE_ENTITY,
    "box_outside": HTTPStatus.UNPROCESSABLE_ENTITY,
    "absent_has_boxes": HTTPStatus.UNPROCESSABLE_ENTITY,
    "shape_invalid": HTTPStatus.UNPROCESSABLE_ENTITY,
    "shape_degenerate": HTTPStatus.UNPROCESSABLE_ENTITY,
    "mask_invalid": HTTPStatus.UNPROCESSABLE_ENTITY,
    "absent_has_shapes": HTTPStatus.UNPROCESSABLE_ENTITY,
    "not_multi_label": HTTPStatus.UNPROCESSABLE_ENTITY,
    "mask_too_large": HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
    "workspace_in_use": HTTPStatus.CONFLICT,
    "port_in_use": HTTPStatus.CONFLICT,
    "app_already_running": HTTPStatus.CONFLICT,
    "invalid_request": HTTPStatus.UNPROCESSABLE_ENTITY,
    "name_empty": HTTPStatus.UNPROCESSABLE_ENTITY,
    "name_too_long": HTTPStatus.UNPROCESSABLE_ENTITY,
    "text_too_long": HTTPStatus.UNPROCESSABLE_ENTITY,
    "name_invalid": HTTPStatus.UNPROCESSABLE_ENTITY,
    "hidden_character": HTTPStatus.UNPROCESSABLE_ENTITY,
    "invalid_color": HTTPStatus.UNPROCESSABLE_ENTITY,
    "invalid_class_order": HTTPStatus.UNPROCESSABLE_ENTITY,
    "type_not_available": HTTPStatus.UNPROCESSABLE_ENTITY,
    "multi_label_needs_classification": HTTPStatus.UNPROCESSABLE_ENTITY,
    "type_unknown": HTTPStatus.UNPROCESSABLE_ENTITY,
    "errors_not_available": HTTPStatus.CONFLICT,
    "groups_not_available": HTTPStatus.CONFLICT,
    "coverage_not_available": HTTPStatus.CONFLICT,
    "likely_level_not_on_curve": HTTPStatus.UNPROCESSABLE_ENTITY,
    "type_required": HTTPStatus.UNPROCESSABLE_ENTITY,
    "type_exists": HTTPStatus.CONFLICT,
    "type_last": HTTPStatus.CONFLICT,
    "type_has_labels": HTTPStatus.CONFLICT,
    "type_not_empty": HTTPStatus.CONFLICT,
    "damaged_file": HTTPStatus.CONFLICT,
    "write_failed": HTTPStatus.SERVICE_UNAVAILABLE,
    "disk_full": HTTPStatus.INSUFFICIENT_STORAGE,
    "disk_space_low": HTTPStatus.INSUFFICIENT_STORAGE,
    "family_not_found": HTTPStatus.NOT_FOUND,
    "device_unavailable": HTTPStatus.CONFLICT,
    "family_not_installed": HTTPStatus.CONFLICT,
    "family_device_not_supported": HTTPStatus.CONFLICT,
    "family_requires_gpu": HTTPStatus.CONFLICT,
    "family_licence_gate": HTTPStatus.CONFLICT,
    "family_params_invalid": HTTPStatus.UNPROCESSABLE_ENTITY,
    "family_param_out_of_range": HTTPStatus.UNPROCESSABLE_ENTITY,
    "ml_python_unavailable": HTTPStatus.SERVICE_UNAVAILABLE,
    "component_not_found": HTTPStatus.NOT_FOUND,
    "component_not_installed": HTTPStatus.CONFLICT,
    "weights_consent_required": HTTPStatus.CONFLICT,
    "sam_not_prepared": HTTPStatus.CONFLICT,
    "sam_decode_failed": HTTPStatus.UNPROCESSABLE_ENTITY,
    "not_enough_examples": HTTPStatus.CONFLICT,
    "detection_version_missing": HTTPStatus.CONFLICT,
    "detection_classes_missing": HTTPStatus.CONFLICT,
    "not_enough_normal": HTTPStatus.CONFLICT,
    "no_anomaly_map": HTTPStatus.NOT_FOUND,
    "no_measure_overlay": HTTPStatus.NOT_FOUND,
    "no_suggestion": HTTPStatus.CONFLICT,
    "no_likely_suggestion": HTTPStatus.CONFLICT,
    "suggestion_changed": HTTPStatus.CONFLICT,
    "sample_changed": HTTPStatus.CONFLICT,
    "nothing_to_undo": HTTPStatus.CONFLICT,
    "nothing_new": HTTPStatus.CONFLICT,
    "family_not_trainable": HTTPStatus.UNPROCESSABLE_ENTITY,
    "family_not_memory": HTTPStatus.UNPROCESSABLE_ENTITY,
    "family_not_of_type": HTTPStatus.UNPROCESSABLE_ENTITY,
    "derived_source_missing": HTTPStatus.CONFLICT,
    "model_not_found": HTTPStatus.NOT_FOUND,
    "region_not_found": HTTPStatus.NOT_FOUND,
    "run_not_found": HTTPStatus.NOT_FOUND,
    "run_not_deletable": HTTPStatus.CONFLICT,
    "model_not_current": HTTPStatus.CONFLICT,
    "no_current_version": HTTPStatus.CONFLICT,
    "no_version_yet": HTTPStatus.CONFLICT,
    "model_is_current": HTTPStatus.CONFLICT,
    "model_in_use": HTTPStatus.CONFLICT,
    "suggestions_not_orphaned": HTTPStatus.CONFLICT,
    "model_not_predictable": HTTPStatus.CONFLICT,
    "model_not_exportable": HTTPStatus.CONFLICT,
    "family_not_exportable": HTTPStatus.CONFLICT,
    "anomaly_not_exportable": HTTPStatus.CONFLICT,
    "multi_label_not_exportable": HTTPStatus.CONFLICT,
    "models_not_comparable": HTTPStatus.CONFLICT,
    "export_not_installed": HTTPStatus.CONFLICT,
    "install_consent_required": HTTPStatus.CONFLICT,
    "extra_install_unavailable": HTTPStatus.CONFLICT,
    "extra_install_failed": HTTPStatus.BAD_GATEWAY,
    "extra_install_offline": HTTPStatus.BAD_GATEWAY,
    "extra_install_git_missing": HTTPStatus.BAD_GATEWAY,
    "extra_install_disk_full": HTTPStatus.INSUFFICIENT_STORAGE,
    "extra_install_timeout": HTTPStatus.BAD_GATEWAY,
    "ml_env_busy": HTTPStatus.CONFLICT,
    "ml_env_create_consent_required": HTTPStatus.CONFLICT,
    "ml_env_rebuild_consent_required": HTTPStatus.CONFLICT,
    "ml_env_delete_consent_required": HTTPStatus.CONFLICT,
    "ml_env_create_failed": HTTPStatus.BAD_GATEWAY,
    "ml_env_damaged": HTTPStatus.CONFLICT,
    "ml_env_external": HTTPStatus.CONFLICT,
    "uninstall_consent_required": HTTPStatus.CONFLICT,
    "extra_in_use": HTTPStatus.CONFLICT,
    "extra_uninstall_failed": HTTPStatus.BAD_GATEWAY,
    "weights_download_failed": HTTPStatus.BAD_GATEWAY,
    "weights_checksum_mismatch": HTTPStatus.BAD_GATEWAY,
    "example_not_found": HTTPStatus.NOT_FOUND,
    "example_consent_required": HTTPStatus.CONFLICT,
    "example_not_downloaded": HTTPStatus.CONFLICT,
    "example_download_failed": HTTPStatus.BAD_GATEWAY,
    "example_invalid": HTTPStatus.BAD_GATEWAY,
}
DEFAULT_STATUS = HTTPStatus.INTERNAL_SERVER_ERROR
# "Consent needed" is a question, not a failure. A browser logs every 4xx answer as a red console error, so a
# client that sends ``X-Consent-Probe`` gets these codes with status 200 and the header ``X-Consent-Needed``.
CONSENT_CODES: frozenset[str] = frozenset(
    {
        "weights_consent_required",
        "example_consent_required",
        "install_consent_required",
        "uninstall_consent_required",
        "ml_env_create_consent_required",
        "ml_env_rebuild_consent_required",
        "ml_env_delete_consent_required",
    }
)
CONSENT_PROBE_HEADER = "x-consent-probe"
CONSENT_NEEDED_HEADER = "X-Consent-Needed"
# Status of a framework error (unknown route, wrong method) -> error code
CODE_BY_STATUS: dict[int, str] = {
    HTTPStatus.NOT_FOUND: "not_found",
    HTTPStatus.METHOD_NOT_ALLOWED: "method_not_allowed",
}
# the limits of the parser of a file upload (Starlette's texts, which carry the number of the limit)
FORM_LIMITS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"Too many files\. Maximum number of files is (\d+)"), "too_many_files", "limit"),
    (re.compile(r"Too many fields\. Maximum number of fields is (\d+)"), "too_many_fields", "limit"),
    (re.compile(r"(?:Part|Field) exceeded maximum size of (\d+)KB"), "form_part_too_large", ""),
)


def form_limit(detail: object) -> tuple[str, Params] | None:
    """Name the limit of a file upload that a framework error reports.

    Args:
        detail: the ``detail`` of the framework error.

    Returns:
        The code and its params (the number of the limit; none for a size), or None when the error is not one
        of them.
    """
    if not isinstance(detail, str):
        return None
    for pattern, code, name in FORM_LIMITS:
        found = pattern.search(detail)
        if found is not None:
            return code, {name: int(found.group(1))} if name else {}
    return None


def pick_language(header: str | None, default: str) -> str:
    """Choose the language of a response from an ``Accept-Language`` header.

    Args:
        header: the header value (for example ``pt-BR,pt;q=0.9,en;q=0.8``), or None.
        default: the language to use when the header names no supported language.

    Returns:
        ``pt`` or ``en``: the supported language with the highest quality (the first one on a tie).
    """
    ranked: list[tuple[float, int, str]] = []
    for position, part in enumerate((header or "").split(",")):
        tag, _, rest = part.strip().partition(";")
        quality = 1.0
        rest = rest.strip()
        if rest.startswith("q="):
            try:
                quality = float(rest[2:])
            except ValueError:
                quality = 0.0
        primary = tag.strip().lower().split("-")[0]
        if primary in LANGUAGES and quality > 0:
            ranked.append((-quality, position, primary))
    return min(ranked)[2] if ranked else default


def status_of(code: str) -> int:
    """Give the HTTP status of an error code.

    Args:
        code: the error code.

    Returns:
        The status; 500 for a code that is not a client error.
    """
    return int(STATUS_BY_CODE.get(code, DEFAULT_STATUS))


def error_response(code: str, params: Params, lang: str) -> JSONResponse:
    """Build the response of an error.

    Args:
        code: the error code.
        params: the values the text of the code needs.
        lang: ``pt`` or ``en``.

    Returns:
        A JSON response ``{detail, code, params}`` with the status of the code.
    """
    body = {"detail": message(code, params, lang), "code": code, "params": public_params(code, params)}
    return JSONResponse(body, status_code=status_of(code))


def request_language(request: Request) -> str:
    """Give the language to answer a request in.

    Args:
        request: the request.

    Returns:
        The language of its ``Accept-Language`` header, else the one of the settings.
    """
    settings: Settings = request.app.state.settings
    return pick_language(request.headers.get("accept-language"), settings.language)


async def app_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Answer an ``AppError`` with the error contract.

    Args:
        request: the request.
        exc: the error (an ``AppError``).

    Returns:
        The JSON response of the error.
    """
    error = cast(AppError, exc)
    response = error_response(error.code, error.params, request_language(request))
    if error.code in CONSENT_CODES and request.headers.get(CONSENT_PROBE_HEADER):
        response.status_code = HTTPStatus.OK
        response.headers[CONSENT_NEEDED_HEADER] = "1"
    return response


def field_of(item: Mapping[str, Any]) -> str:
    """Name the field of one validation error, with the allowed values when it must be one of a list.

    A body that is not JSON is named ``body`` (its error points at a character, not at a field).

    Args:
        item: one error of a ``RequestValidationError``.

    Returns:
        ``name``, ``body`` or ``name (value1, value2)``.
    """
    if item["type"] == "json_invalid":
        return "body"
    name = ".".join(str(part) for part in item["loc"][1:]) or str(item["loc"][0])
    expected = item.get("ctx", {}).get("expected") if item["type"] in CHOICE_ERRORS else None
    if isinstance(expected, str) and QUOTED.findall(expected):
        return f"{name} ({', '.join(QUOTED.findall(expected))})"
    return name


async def validation_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Answer a request that does not have the expected shape with the code ``invalid_request``.

    Only the names of the wrong fields are sent, never the values sent; a field limited to a list of values
    also carries that list.

    Args:
        request: the request.
        exc: the validation error (a ``RequestValidationError``).

    Returns:
        A 422 response with the error contract.
    """
    errors = cast(RequestValidationError, exc).errors()
    fields = sorted({field_of(item) for item in errors})
    error = InvalidRequest(", ".join(fields))
    return error_response(error.code, error.params, request_language(request))


async def http_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Answer a framework error (unknown route, wrong method, a body it cannot parse) with the error contract.

    Args:
        request: the request.
        exc: the error (a Starlette ``HTTPException``).

    Returns:
        The response, with the code ``not_found``, ``method_not_allowed``, a limit of a file upload
        (``too_many_files``, ``too_many_fields``, ``form_part_too_large``, 413), ``invalid_request`` naming
        ``body`` (422, a form body that cannot be parsed, as for a broken JSON body) or ``unknown``.
    """
    error = cast(StarletteHTTPException, exc)
    if error.status_code == HTTPStatus.BAD_REQUEST:
        broken = InvalidRequest("body")
        limit = form_limit(error.detail) or (broken.code, broken.params)
        return error_response(*limit, request_language(request))
    status = error.status_code
    code = CODE_BY_STATUS.get(status, UNKNOWN_CODE)
    params: Params = {} if code != UNKNOWN_CODE else {"code": str(status)}
    response = error_response(code, params, request_language(request))
    response.status_code = status
    return response


async def unexpected_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Answer an unexpected failure with the generic code ``unknown`` and log it; no traceback is sent.

    Args:
        request: the request.
        exc: the failure.

    Returns:
        A 500 response with the error contract.
    """
    LOGGER.error("unexpected failure on %s %s", request.method, request.url.path, exc_info=exc)
    return error_response(UNKNOWN_CODE, {"code": "500"}, request_language(request))


def install(app: FastAPI) -> None:
    """Register the handlers of the error contract.

    Args:
        app: the application.
    """
    app.add_exception_handler(AppError, app_error_handler)
    app.add_exception_handler(RequestValidationError, validation_error_handler)
    app.add_exception_handler(StarletteHTTPException, http_error_handler)
    app.add_exception_handler(Exception, unexpected_error_handler)
