"""Errors of workers, families, components, suggestions and models."""

from collections.abc import Mapping, Sequence

from continuous_learning.core.errors import AppError, Params
from continuous_learning.core.errors_install import component_names


class WorkerCrashed(AppError):
    """A worker process ended without its final line; ``stderr`` holds its last lines, secrets masked."""

    def __init__(self, exit_code: int | None, stderr: str) -> None:
        super().__init__(
            "worker_crashed", {"exit_code": "?" if exit_code is None else exit_code, "stderr": stderr}
        )


class SamNotPrepared(AppError):
    """Click-to-segment was asked for masks on an image whose embedding is not computed yet."""

    def __init__(self, image_id: str) -> None:
        super().__init__("sam_not_prepared", {"image": image_id})


class SamDecodeFailed(AppError):
    """The warm worker of click-to-segment could not turn the prompt into masks (``reason`` says why)."""

    def __init__(self, reason: str) -> None:
        super().__init__("sam_decode_failed", {"reason": reason})


class WorkerTimeout(AppError):
    """A worker wrote nothing for longer than the watchdog allows, so its process tree was stopped."""

    def __init__(self, seconds: float) -> None:
        super().__init__("worker_timeout", {"seconds": round(seconds)})


class WorkerTimeLimit(AppError):
    """A worker ran longer than the limit of the settings, so its process tree was stopped."""

    def __init__(self, seconds: float) -> None:
        super().__init__("worker_time_limit", {"minutes": round(seconds / 60)})


class WorkerOutOfMemory(AppError):
    """A worker ran out of memory: of the system, or of the GPU (with its own code and text)."""

    def __init__(self, gpu: bool = False) -> None:
        super().__init__("worker_out_of_gpu_memory" if gpu else "worker_out_of_memory")


class WorkerStalled(AppError):
    """A worker sent only heartbeats for longer than the watchdog allows: stuck, so it was stopped."""

    def __init__(self, seconds: float) -> None:
        super().__init__("worker_stalled", {"seconds": round(seconds)})


class WorkerProtocol(AppError):
    """A worker wrote a line that does not follow the protocol, so it was stopped."""

    def __init__(self, reason: str) -> None:
        super().__init__("worker_protocol", {"reason": reason})


class WorkerProtocolMismatch(AppError):
    """The worker speaks another version of the protocol than the server (an outdated install)."""

    def __init__(self, found: object, supported: int) -> None:
        super().__init__("worker_protocol_mismatch", {"found": str(found), "supported": supported})


class WorkerError(AppError):
    """The worker reported a failure of the family that has no code of its own."""

    def __init__(self, error: str, detail: str) -> None:
        super().__init__("worker_error", {"error": error, "message": detail})


class DeviceUnavailable(AppError):
    """The device asked for does not exist (or the ML Python cannot use it)."""

    def __init__(self, device: str) -> None:
        super().__init__("device_unavailable", {"device": device})


class MlPythonUnavailable(AppError):
    """The ML Python cannot be started or did not answer the device probe."""

    def __init__(self, path: str, reason: str) -> None:
        super().__init__("ml_python_unavailable", {"path": path, "reason": reason})


class FamilyNotFound(AppError):
    """There is no model family with the id (or its manifest is damaged)."""

    def __init__(self, family: str) -> None:
        super().__init__("family_not_found", {"family": family})


class FamilyNotInstalled(AppError):
    """The ML Python lacks packages the family needs; ``extra`` is what to install."""

    def __init__(self, family: str, extra: str, missing: Sequence[str]) -> None:
        super().__init__(
            "family_not_installed",
            {
                "family": family,
                "extra": extra,
                "name": component_names(extra),
                "missing": ", ".join(missing),
            },
        )


class FamilyDeviceNotSupported(AppError):
    """The family does not run on the device asked for (``no`` in its manifest)."""

    def __init__(self, family: str, device: str) -> None:
        super().__init__("family_device_not_supported", {"family": family, "device": device})


class FamilyRequiresGpu(AppError):
    """The family runs only on a GPU and no GPU can be used."""

    def __init__(self, family: str) -> None:
        super().__init__("family_requires_gpu", {"family": family})


class FamilyLicenceGate(AppError):
    """The family's licence must be accepted before it is used."""

    def __init__(self, family: str) -> None:
        super().__init__("family_licence_gate", {"family": family})


class FamilyParamsInvalid(AppError):
    """A parameter given for a family is unknown or outside what its schema allows.

    Args:
        family: the family id.
        name: the parameter key.
        family_name: the name of the family as the interface shows it (a text per language), or the id.
        field_name: the label of the parameter as the interface shows it (a text per language), or the key.
    """

    def __init__(
        self,
        family: str,
        name: str,
        family_name: Mapping[str, str] | str = "",
        field_name: Mapping[str, str] | str = "",
    ) -> None:
        names = {"family_name": family_name or family, "field_name": field_name or name}
        super().__init__("family_params_invalid", {"family": family, "field": name, **names})


class FamilyParamOutOfRange(AppError):
    """A number given for a parameter of a family is outside the range its schema allows.

    Args:
        family: the family id.
        name: the parameter key.
        family_name: the name of the family as the interface shows it (a text per language), or the id.
        field_name: the label of the parameter as the interface shows it (a text per language), or the key.
        minimum: the smallest value allowed.
        maximum: the largest value allowed.
    """

    def __init__(
        self,
        family: str,
        name: str,
        family_name: Mapping[str, str] | str,
        field_name: Mapping[str, str] | str,
        minimum: float,
        maximum: float,
    ) -> None:
        names = {"family_name": family_name or family, "field_name": field_name or name}
        bounds = {"minimum": minimum, "maximum": maximum}
        super().__init__("family_param_out_of_range", {"family": family, "field": name, **names, **bounds})


class ComponentNotFound(AppError):
    """There is no shared network (component) with the id or the variant (or its file is damaged)."""

    def __init__(self, component: str) -> None:
        super().__init__("component_not_found", {"component": component})


class ComponentNotInstalled(AppError):
    """The ML Python lacks packages a component needs; ``extra`` is what to install."""

    def __init__(self, component: str, extra: str, missing: Sequence[str]) -> None:
        super().__init__(
            "component_not_installed",
            {
                "component": component,
                "extra": extra,
                "name": component_names(extra),
                "missing": ", ".join(missing),
            },
        )


class WeightsConsentRequired(AppError):
    """The weights (or the model code) of a component are not downloaded and need the person's consent.

    ``licence_url`` is set when the licence allows research and other non-commercial use only: the interface
    then shows it and asks the person to accept it before the download. ``label`` is the name the person knows
    (``DINOv2 ViT-S/14``) and the question uses it instead of the ids.
    """

    def __init__(
        self, component: str, variant: str, size: int, licence: str, licence_url: str = "", label: str = ""
    ) -> None:
        params: dict[str, object] = {
            "component": component,
            "variant": variant,
            "bytes": size,
            "mb": round(size / 1_000_000),
            "licence": licence,
        }
        if label:
            params["label"] = label
        if licence_url:
            params.update(non_commercial=True, licence_url=licence_url)
        super().__init__("weights_consent_required", params)


class NotEnoughExamples(AppError):
    """There are too few examples to learn from: at least two classes need two examples each."""

    def __init__(self, classes: int, minimum: int, per_class: int) -> None:
        super().__init__(
            "not_enough_examples", {"classes": classes, "minimum": minimum, "per_class": per_class}
        )


class NothingNew(AppError):
    """No label changed since the newest version of the same family and settings: learning would copy it."""

    def __init__(self, version: int) -> None:
        super().__init__("nothing_new", {"model": version})


class DetectionVersionMissing(AppError):
    """A family that derives its masks from the boxes of a detection version has none to read."""

    def __init__(self) -> None:
        super().__init__("detection_version_missing")


class DetectionClassesMissing(AppError):
    """No class of the segmentation type has a class of the same name in the current detection version."""

    def __init__(self, version: int) -> None:
        super().__init__("detection_classes_missing", {"version": version})


class NotEnoughNormal(AppError):
    """The anomaly type has too few images labelled Normal to learn what Normal looks like."""

    def __init__(self, normal: int, minimum: int, suggest: int) -> None:
        super().__init__("not_enough_normal", {"normal": normal, "minimum": minimum, "suggest": suggest})


class NoAnomalyMap(AppError):
    """An image has no score map to show.

    ``reason`` is ``kept_to_measure``, ``no_version``, ``labeled`` or ``no_map``.
    """

    def __init__(self, image_id: str, reason: str) -> None:
        super().__init__("no_anomaly_map", {"image": image_id, "reason": reason})


class NoMeasureOverlay(AppError):
    """An image has no overlay of the measure to show: ``reason`` says why (``no_regions``, ``no_map``...)."""

    def __init__(self, image_id: str, reason: str) -> None:
        super().__init__("no_measure_overlay", {"image": image_id, "reason": reason})


class NoSuggestion(AppError):
    """An image has no suggestion to accept (none, "Don't know", or a person already labelled it)."""

    def __init__(self, image_id: str) -> None:
        super().__init__("no_suggestion", {"image": image_id})


class SuggestionChanged(AppError):
    """The suggestion a person answered was replaced by a newer version since the screen showed it."""

    def __init__(self, image_id: str, model: int | None, run: str | None, current: Params | None) -> None:
        super().__init__(
            "suggestion_changed", {"image": image_id, "model": model, "run": run, "suggestion": current}
        )


class SampleChanged(AppError):
    """The Likely suggestions of a batch come from other runs than the sample a person checked."""

    def __init__(self) -> None:
        super().__init__("sample_changed")


class NoLikelySuggestion(AppError):
    """A batch accept was asked where no image pending review has a Likely suggestion."""

    def __init__(self) -> None:
        super().__init__("no_likely_suggestion")


class NothingToUndo(AppError):
    """The last write of an image is not a review of a suggestion, so there is no review to take back."""

    def __init__(self, image_id: str) -> None:
        super().__init__("nothing_to_undo", {"image": image_id})


class FamilyNotTrainable(AppError):
    """The family asked to train does not train (its approach is not ``finetune``)."""

    def __init__(self, family: str) -> None:
        super().__init__("family_not_trainable", {"family": family})


class EpochsNeedFinetune(AppError):
    """Epochs were given with no family, and the default family of the type learns from the examples."""

    def __init__(self) -> None:
        super().__init__("epochs_need_finetune", {})


class DerivedSourceMissing(AppError):
    """A family that derives boxes has no region model to derive them from."""

    def __init__(self, reason: str) -> None:
        super().__init__("derived_source_missing", {"reason": reason})


class FamilyNotMemory(AppError):
    """The family asked to learn from examples does not (it is not a ``memory`` classification family)."""

    def __init__(self, family: str) -> None:
        super().__init__("family_not_memory", {"family": family})


class FamilyNotOfType(AppError):
    """The family asked for is not one of the families of the annotation type."""

    def __init__(self, family: str, annotation_type: str, families: str) -> None:
        super().__init__(
            "family_not_of_type", {"family": family, "type": annotation_type, "families": families}
        )


class RunNotFound(AppError):
    """No run of the annotation type has this job."""

    def __init__(self, job: str) -> None:
        super().__init__("run_not_found", {"job": job})


class RunNotDeletable(AppError):
    """Only a cancelled or failed run can be deleted: a finished one belongs to its version."""

    def __init__(self, job: str, state: str) -> None:
        super().__init__("run_not_deletable", {"job": job, "state": state})


class ModelNotFound(AppError):
    """No model version has this number in the annotation type."""

    def __init__(self, model: int) -> None:
        super().__init__("model_not_found", {"model": model})


class NoVersionYet(AppError):
    """The annotation type has no version that could answer, so there is nothing to predict with."""

    def __init__(self, annotation_type: str) -> None:
        super().__init__("no_version_yet", {"type": annotation_type})


class ModelNotCurrent(AppError):
    """The version asked is not the one that answers: the current one, else the newest while none is current.

    While no version is current the code is ``no_current_version`` and names the newest one, the only
    version that answers then.
    """

    def __init__(self, model: int, current: int | None, newest: int | None = None) -> None:
        if current is None:
            super().__init__("no_current_version", {"model": model, "newest": newest})
        else:
            super().__init__("model_not_current", {"model": model, "current": current})


class SuggestionsNotOrphaned(AppError):
    """The version the suggestions come from exists, so they are not cleared as left behind."""

    def __init__(self, model: int | None) -> None:
        super().__init__("suggestions_not_orphaned", {"model": model})


class ModelIsCurrent(AppError):
    """The current version cannot be deleted: another one must be made current first."""

    def __init__(self, model: int) -> None:
        super().__init__("model_is_current", {"model": model})


class ModelInUse(AppError):
    """A job of the queue uses the version (a prediction, an export or the writing of its suggestions)."""

    def __init__(self, model: int, reason: str) -> None:
        super().__init__("model_in_use", {"model": model, "reason": reason})


class ModelNotPredictable(AppError):
    """A version of the memory family is not run again: learning again refreshes its suggestions."""

    def __init__(self, model: int) -> None:
        super().__init__("model_not_predictable", {"model": model})


class ModelNotExportable(AppError):
    """A memory version learned before its head was kept with it: learning again makes one that exports."""

    def __init__(self, model: int) -> None:
        super().__init__("model_not_exportable", {"model": model})


class ModelFilesMissing(AppError):
    """A version whose card lists model files that its folder lacks (an archive imported without them)."""

    def __init__(self, model: int) -> None:
        super().__init__("model_files_missing", {"model": model})


class FamilyNotExportable(AppError):
    """The family of a version has no export to ONNX: it finds by example, derives, or does not export."""

    def __init__(self, model: int, family: str) -> None:
        super().__init__("family_not_exportable", {"model": model, "family": family})


class ExportCheckFailed(AppError):
    """The exported file does not give the answers of the model: nothing is written in the folder."""

    def __init__(self, model: int, difference: float | None) -> None:
        super().__init__("export_check_failed", {"model": model, "difference": difference})


class AnomalyNotExportable(AppError):
    """The anomaly type keeps a bank of Normal patches, not a model with a head: it has no ONNX export."""

    def __init__(self, model: int) -> None:
        super().__init__("anomaly_not_exportable", {"model": model})


class MultiLabelNotExportable(AppError):
    """A version of several classes per image keeps one sigmoid per class, a head the ONNX export lacks."""

    def __init__(self, model: int) -> None:
        super().__init__("multi_label_not_exportable", {"model": model})


class ModelsNotComparable(AppError):
    """Two versions cannot be compared (no answers kept, another type, no common reference image)."""

    def __init__(self, a: int, b: int, reason: str) -> None:
        super().__init__("models_not_comparable", {"a": a, "b": b, "reason": reason})


class ErrorsNotAvailable(AppError):
    """The errors of a version cannot be shown: it was made before its answers were kept."""

    def __init__(self, number: int) -> None:
        super().__init__("errors_not_available", {"model": number})


class GroupsNotAvailable(AppError):
    """The measure of a version cannot be split by the grouping asked (nothing kept, a type without it)."""

    def __init__(self, number: int, reason: str) -> None:
        super().__init__("groups_not_available", {"model": number, "reason": reason})


class LikelyLevelNotOnCurve(AppError):
    """The level sent is not one of the levels of the coverage curve of a version with enough answers."""

    def __init__(self, number: int, low: float, high: float) -> None:
        super().__init__("likely_level_not_on_curve", {"model": number, "low": low, "high": high})


class CoverageNotAvailable(AppError):
    """The coverage of the Likely level cannot be drawn for a version (no answers kept, or no levels)."""

    def __init__(self, number: int, reason: str) -> None:
        super().__init__("coverage_not_available", {"model": number, "reason": reason})


class RegionNotFound(AppError):
    """The project has no region with this id."""

    def __init__(self, region_id: str) -> None:
        super().__init__("region_not_found", {"region": region_id})
