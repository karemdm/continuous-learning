"""Errors of installing extras, downloading weights and the examples."""

from collections.abc import Sequence

from continuous_learning.core.errors import LANGUAGES, AppError, texts


def component_names(extras: str) -> dict[str, str]:
    """Name the components of extras as the interface shows them, in each language.

    Args:
        extras: one extra (``seggpt``) or several joined by a comma (``ml, sam``).

    Returns:
        ``{"pt": ..., "en": ...}`` with the names joined by a comma; an extra with no name keeps its id.
    """
    ids = [extra.strip() for extra in extras.split(",") if extra.strip()]
    return {
        lang: ", ".join(texts(lang).get(f"ui.components.name.{extra}", extra) for extra in ids)
        for lang in LANGUAGES
    }


class ExportNotInstalled(AppError):
    """The ML Python lacks what an ONNX export needs.

    Args:
        extra: the optional dependency group that installs it (``onnx``).
        missing: the packages that are missing.
    """

    def __init__(self, extra: str, missing: Sequence[str]) -> None:
        super().__init__("export_not_installed", {"extra": extra, "missing": ", ".join(missing)})


class InstallConsentRequired(AppError):
    """Installing the packages of an extra needs the person's consent.

    Args:
        extra: the extra to install (``sam``).
        licence: the licence of the family that needs it.
    """

    def __init__(self, extra: str, licence: str) -> None:
        super().__init__("install_consent_required", {"extra": extra, "licence": licence})


class ExtraInstallUnavailable(AppError):
    """The application cannot install the extra itself; the person runs the command in the ML environment."""

    def __init__(self, extra: str) -> None:
        super().__init__("extra_install_unavailable", {"extra": extra})


class ExtraInstallFailed(AppError):
    """Installing the extra failed; ``reason`` stays in the log (it can hold paths).

    ``cause`` is the general kind of the failure when known (``offline``, ``git_missing``, ``disk_full``,
    ``timeout``); it
    picks the code, so the text can say it without any detail. Empty is the generic failure.
    """

    def __init__(self, extra: str, reason: str, cause: str = "") -> None:
        code = f"extra_install_{cause}" if cause else "extra_install_failed"
        super().__init__(code, {"extra": extra, "component": component_names(extra), "reason": reason})


class MlEnvBusy(AppError):
    """The ML environment cannot change while a machine-learning job is waiting or running."""

    def __init__(self) -> None:
        super().__init__("ml_env_busy")


class MlEnvCreateFailed(AppError):
    """The ML environment of the application could not be made; the detail stays in the log."""

    def __init__(self) -> None:
        super().__init__("ml_env_create_failed")


class MlEnvDamaged(AppError):
    """The managed ML environment lost files it needs (its pip); rebuilding it brings them back."""

    def __init__(self) -> None:
        super().__init__("ml_env_damaged")


class MlEnvExternal(AppError):
    """The ML Python is an environment the application does not manage and cannot install packages in."""

    def __init__(self) -> None:
        super().__init__("ml_env_external")


class MlEnvConsentRequired(AppError):
    """Creating, rebuilding or deleting the managed ML environment needs the person's consent.

    Args:
        action: ``create``, ``rebuild`` or ``delete``; it picks the code, so the text names the action.
    """

    def __init__(self, action: str) -> None:
        super().__init__(f"ml_env_{action}_consent_required")


class UninstallConsentRequired(AppError):
    """Removing an extra needs the person's consent.

    Args:
        extra: the extra to remove.
        versions: how many versions of the projects use a family of the extra.
        current: how many of them are the current version of their type.
        projects: the names of the projects those versions belong to.
    """

    def __init__(self, extra: str, versions: int = 0, current: int = 0, projects: Sequence[str] = ()) -> None:
        super().__init__(
            "uninstall_consent_required",
            {"extra": extra, "versions": versions, "current": current, "projects": list(projects)},
        )


class ExtraInUse(AppError):
    """The current version of a type uses a family of the extra; removing it needs a reinforced consent.

    Args:
        extra: the extra to remove.
        versions: how many versions use a family of the extra.
        current: how many of them are the current version of their type.
        projects: the names of the projects those versions belong to.
    """

    def __init__(self, extra: str, versions: int, current: int, projects: Sequence[str]) -> None:
        super().__init__(
            "extra_in_use",
            {"extra": extra, "versions": versions, "current": current, "projects": list(projects)},
        )


class ExtraUninstallFailed(AppError):
    """Removing the packages of an extra failed; the detail stays in the log."""

    def __init__(self, extra: str) -> None:
        super().__init__("extra_uninstall_failed", {"extra": extra, "component": component_names(extra)})


class WeightsDownloadFailed(AppError):
    """The weights could not be downloaded (no network, server error); nothing was kept."""

    def __init__(self, component: str, reason: str) -> None:
        super().__init__("weights_download_failed", {"component": component, "reason": reason})


class WeightsChecksumMismatch(AppError):
    """The downloaded weights are not the pinned file (size or SHA-256 differ); they were deleted."""

    def __init__(self, component: str, expected: str, found: str) -> None:
        super().__init__(
            "weights_checksum_mismatch", {"component": component, "expected": expected, "found": found}
        )


class ExampleNotFound(AppError):
    """There is no example project with the id."""

    def __init__(self, example: str) -> None:
        super().__init__("example_not_found", {"example": example})


class ExampleConsentRequired(AppError):
    """The example project is not downloaded and downloading it needs the person's consent."""

    def __init__(self, example: str, licence: str, source: str, size: int = 0) -> None:
        super().__init__(
            "example_consent_required",
            {
                "example": example,
                "licence": licence,
                "source": source,
                "bytes": size,
                "mb": round(size / 1_000_000),
            },
        )


class ExampleNotDownloaded(AppError):
    """A project cannot be made from an example whose images were not downloaded yet."""

    def __init__(self, example: str) -> None:
        super().__init__("example_not_downloaded", {"example": example})


class ExampleDownloadFailed(AppError):
    """The example could not be downloaded (no network, server error); nothing was kept."""

    def __init__(self, example: str, reason: str) -> None:
        super().__init__("example_download_failed", {"example": example, "reason": reason})


class ExampleInvalid(AppError):
    """The downloaded file is not the pinned one or does not hold what the catalogue says; it was deleted."""

    def __init__(self, example: str) -> None:
        super().__init__("example_invalid", {"example": example})
