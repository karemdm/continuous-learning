"""Errors of images, folders, files, tables and the export of a dataset."""

from collections.abc import Sequence

from continuous_learning.core.errors import IMAGE_REFUSAL_CODES, AppError, Params


class ImageRefused(AppError):
    """A file of an import was refused; ``code`` says why (it is also the reason in the import report)."""

    def __init__(self, code: str, params: Params | None = None) -> None:
        if code not in IMAGE_REFUSAL_CODES:
            raise ValueError(f"{code} is not an image refusal code")
        super().__init__(code, params)


class ImageNotFound(AppError):
    """No project has an image with the id."""

    def __init__(self, image_id: str) -> None:
        super().__init__("image_not_found", {"image": image_id})


class ImageFileMissing(AppError):
    """A project lists the image but the store does not hold its file (an archive made without the images)."""

    def __init__(self, image_id: str) -> None:
        super().__init__("image_file_missing", {"image": image_id})


class FolderNotFound(AppError):
    """The folder to import does not exist or is not a folder."""

    def __init__(self, path: str) -> None:
        super().__init__("folder_not_found", {"path": path})


class FolderHasNoImage(AppError):
    """The folder was imported and nothing came of it: no image and no file refused (others are ignored)."""

    def __init__(self) -> None:
        super().__init__("folder_has_no_image")


class PathUnreachable(AppError):
    """A typed path is on a network share that does not answer (the wait would block the request)."""

    def __init__(self, path: str) -> None:
        super().__init__("path_unreachable", {"path": path})


class FolderNotReadable(AppError):
    """The folder to import exists but this program may not read it."""

    def __init__(self, path: str) -> None:
        super().__init__("folder_not_readable", {"path": path})


class FolderIsSystem(AppError):
    """The folder chosen is a system folder (or in one): a warning the person can confirm."""

    def __init__(self, path: str) -> None:
        super().__init__("folder_is_system", {"path": path})


class FolderNotAbsolute(AppError):
    """A typed folder or file is not a full path (it would be read from where the app runs)."""

    def __init__(self, path: str) -> None:
        super().__init__("folder_not_absolute", {"path": path})


class FolderIsDriveRoot(AppError):
    """The folder chosen is the root of a drive: a warning the person can confirm."""

    def __init__(self, path: str) -> None:
        super().__init__("folder_is_drive_root", {"path": path})


class FileNotFound(AppError):
    """The file to import (a CSV) does not exist or is not a file."""

    def __init__(self, path: str) -> None:
        super().__init__("file_not_found", {"path": path})


class FileNotReadable(AppError):
    """The file to import exists but this program may not read it."""

    def __init__(self, path: str) -> None:
        super().__init__("file_not_readable", {"path": path})


class VideoExtraMissing(AppError):
    """Reading a video needs the ``video`` extra (OpenCV) in the ML Python, and it is not installed."""

    def __init__(self) -> None:
        super().__init__("video_extra_missing")


class VideoTypeUnsupported(AppError):
    """The file chosen is not a video of a type the import reads (by its extension)."""

    def __init__(self, path: str) -> None:
        super().__init__("video_type_unsupported", {"path": path})


class VideoNotReadable(AppError):
    """The video could not be opened or has no frame rate or no frame."""

    def __init__(self, path: str) -> None:
        super().__init__("video_not_readable", {"path": path})


class VideoMissing(AppError):
    """The video of an import that goes on is no longer where it was: the job can resume once it is back."""

    resumable = True

    def __init__(self, path: str, name: str) -> None:
        super().__init__("video_missing", {"path": path, "name": name})


class VideoRangeEmpty(AppError):
    """The start and the end chosen leave no frame of the video to take."""

    def __init__(self) -> None:
        super().__init__("video_range_empty")


class VideoRangeReversed(AppError):
    """The end chosen is not after the start."""

    def __init__(self) -> None:
        super().__init__("video_range_reversed")


class TableNotReadable(AppError):
    """The CSV is empty, has no header or is not text this program can read."""

    def __init__(self, path: str) -> None:
        super().__init__("table_not_readable", {"path": path})


class CsvNotText(AppError):
    """The CSV is neither UTF-8 nor Windows-1252 text (it holds control characters or undefined bytes)."""

    def __init__(self, path: str) -> None:
        super().__init__("csv_not_text", {"path": path})


class BoxFileNotReadable(AppError):
    """A file of boxes (COCO JSON, CVAT XML, a YOLO label) is too large, is not text or has not the format."""

    def __init__(self, path: str) -> None:
        super().__init__("box_file_not_readable", {"path": path})


class BoxFileUnsafe(AppError):
    """A CVAT XML declares a DOCTYPE or an entity, which is refused (entities could exhaust the memory)."""

    def __init__(self, path: str) -> None:
        super().__init__("box_file_unsafe", {"path": path})


class BoxFileUnsupported(AppError):
    """The file is not a kind of file of boxes this program reads (for example a CVAT video export)."""

    def __init__(self, path: str) -> None:
        super().__init__("box_file_unsupported", {"path": path})


class TrackFileIncomplete(AppError):
    """A track file (MOT, CVAT for video) does not say how many frames its video has, or is not readable."""

    def __init__(self, path: str) -> None:
        super().__init__("track_file_incomplete", {"path": path})


class TrackFileTooLarge(AppError):
    """A track file (MOT ``gt.txt``, CVAT for video XML) is larger than a track file of one video is read."""

    def __init__(self, path: str, max_mb: int) -> None:
        super().__init__("track_file_too_large", {"path": path, "max_mb": max_mb})


class TrackVideoNotFound(AppError):
    """No video of the project has the name a track file gives: its boxes have no frames to go on."""

    def __init__(self, name: str) -> None:
        super().__init__("track_video_not_found", {"name": name})


class TrackVideoFrames(AppError):
    """The video of the project with the name of a track file has another number of frames than the file."""

    def __init__(self, name: str, file_frames: int, project_frames: int) -> None:
        super().__init__(
            "track_video_frames", {"name": name, "file_frames": file_frames, "project_frames": project_frames}
        )


class TrackVideoAmbiguous(AppError):
    """Several videos of the project have the name and the frame count a track file gives."""

    def __init__(self, name: str) -> None:
        super().__init__("track_video_ambiguous", {"name": name})


class ShapesNotFound(AppError):
    """A YOLO-seg folder has no image with a label file: nothing would be imported."""

    def __init__(self, path: str) -> None:
        super().__init__("shapes_not_found", {"path": path})


class BoxFormatUnknown(AppError):
    """The format of a source of boxes was not named and cannot be told from its path."""

    def __init__(self, path: str) -> None:
        super().__init__("box_format_unknown", {"path": path})


class ShapeNeedsFile(AppError):
    """The format chosen for polygons or masks reads a file (COCO, CVAT XML) and the path is a folder."""

    def __init__(self) -> None:
        super().__init__("shape_needs_file")


class ShapeNeedsFolder(AppError):
    """The format chosen for polygons or masks reads a folder (YOLO-seg, mask PNG) and the path is a file."""

    def __init__(self) -> None:
        super().__init__("shape_needs_folder")


class BoxImportEmpty(AppError):
    """A source of boxes gave no image to import: the person learns why instead of a plain "0 added"."""

    def __init__(self, annotation_format: str, orphans: int, missing: int) -> None:
        super().__init__(
            "box_import_empty", {"format": annotation_format, "orphans": orphans, "missing": missing}
        )


class ColumnMissing(AppError):
    """A column chosen for the import is not in the CSV header."""

    def __init__(self, column: str, columns: Sequence[str] = ()) -> None:
        super().__init__("column_missing", {"column": column, "columns": ", ".join(columns)})


class TooFewColumns(AppError):
    """The CSV has fewer than the two columns an import needs (the file and the class)."""

    def __init__(self, columns: Sequence[str]) -> None:
        super().__init__("csv_too_few_columns", {"columns": ", ".join(columns), "count": len(columns)})


class FolderNameInvalid(AppError):
    """The name typed for a new folder is empty, too long, or not a single plain folder name."""

    def __init__(self, name: str) -> None:
        super().__init__("folder_name_invalid", {"name": name})


class FolderExists(AppError):
    """A new folder was asked for, but something of that name is already there."""

    def __init__(self, path: str) -> None:
        super().__init__("folder_exists", {"path": path})


class ExportFolderNotEmpty(AppError):
    """The folder chosen for an export already has files: an export never overwrites anything."""

    def __init__(self, path: str) -> None:
        super().__init__("export_folder_not_empty", {"path": path})


class ExportFolderNotWritable(AppError):
    """This program is not allowed to write in the folder chosen for an export (permissions)."""

    def __init__(self, path: str) -> None:
        super().__init__("export_folder_not_writable", {"path": path})


class ExportPathTooLong(AppError):
    """The folder chosen for an export, or a file written in it, has a longer path than the system takes."""

    def __init__(self, path: str) -> None:
        super().__init__("export_path_too_long", {"path": path})


class ExportNameEnd(AppError):
    """A folder of the path chosen for an export ends with a dot or a space, which Windows drops."""

    def __init__(self, name: str) -> None:
        super().__init__("export_name_end", {"name": name})


class ExportWriteFailed(AppError):
    """A file of an export could not be written for another reason than space or permission (a lock)."""

    def __init__(self, path: str) -> None:
        super().__init__("export_write_failed", {"path": path})


class ExportParentNotFound(AppError):
    """The folder chosen for an export is new, but the folder above it does not exist."""

    def __init__(self, path: str, parent: str) -> None:
        super().__init__("export_parent_not_found", {"path": path, "parent": parent})


class PathInsideWorkspace(AppError):
    """A path chosen by the person is the data folder of the app or is inside it."""

    def __init__(self, path: str) -> None:
        super().__init__("path_inside_workspace", {"path": path})


class NothingToExport(AppError):
    """No image of the project matches what was asked to export."""

    def __init__(self) -> None:
        super().__init__("nothing_to_export")


class ExportNoVideo(AppError):
    """An export of tracks (``mot``, ``cvat_video``) in a project that has no video."""

    def __init__(self) -> None:
        super().__init__("export_no_video")


class ExportVideoNeeded(AppError):
    """An export of tracks (``mot``, ``cvat_video``) did not name the video whose frames it writes."""

    def __init__(self, videos: str) -> None:
        super().__init__("export_video_needed", {"videos": videos})


class ExportVideoUnknown(AppError):
    """An export of tracks names a video that has no active frame in the project."""

    def __init__(self, video: str, videos: str) -> None:
        super().__init__("export_video_unknown", {"video": video, "videos": videos})


class NoResultsToExport(AppError):
    """No chosen image has a suggestion waiting for review: an export of the results has nothing to write."""

    def __init__(self) -> None:
        super().__init__("no_results_to_export")


class ExportFormatType(AppError):
    """A format that does not write the labels of the type exported: mask PNG for boxes, VOC for shapes."""

    def __init__(self, export_format: str) -> None:
        super().__init__("export_format_type", {"format": export_format})


class ExportOutputFormat(AppError):
    """A format of polygons and masks that does not write the output asked for."""

    def __init__(self, export_format: str, output: str) -> None:
        super().__init__("export_output_format", {"format": export_format, "output": output})


class ExportOptionType(AppError):
    """An export option its annotation type does not read: a layout for boxes, a format for classes."""

    def __init__(self, option: str, annotation_type: str) -> None:
        super().__init__("export_option_type", {"option": option, "type": annotation_type})


class SplitShares(AppError):
    """The shares of train, validation and test do not add up to 100, or train has none."""

    def __init__(self, train: int, val: int, test: int) -> None:
        super().__init__("split_shares", {"train": train, "val": val, "test": test})


class TrainingSetFormat(AppError):
    """A training set asked in a format its annotation type is not written in."""

    def __init__(self, export_format: str, annotation_type: str) -> None:
        super().__init__("training_set_format", {"format": export_format, "type": annotation_type})


class VersionDataMissing(AppError):
    """A version made before the ids of the images it learned from were kept: its data cannot be exported."""

    def __init__(self, model: int) -> None:
        super().__init__("version_data_missing", {"model": model})


class TagNameEmpty(AppError):
    """A tag with nothing in it but spaces."""

    def __init__(self) -> None:
        super().__init__("tag_name_empty")


class TagNameTooLong(AppError):
    """A tag longer than the most allowed."""

    def __init__(self, length: int, maximum: int) -> None:
        super().__init__("tag_name_too_long", {"length": length, "max": maximum})


class TagNameSeparator(AppError):
    """A tag with ``;`` in it, the character that joins the tags of an image in the CSV export."""

    def __init__(self, character: str) -> None:
        super().__init__("tag_name_separator", {"character": character})


class TagNotFound(AppError):
    """No image of the project has the tag."""

    def __init__(self, name: str) -> None:
        super().__init__("tag_not_found", {"tag": name})


class FlagNoteTooLong(AppError):
    """A flag note longer than the most allowed."""

    def __init__(self, length: int, maximum: int) -> None:
        super().__init__("flag_note_too_long", {"length": length, "max": maximum})


class NoteEmpty(AppError):
    """An annotator note with nothing in it but spaces."""

    def __init__(self) -> None:
        super().__init__("note_empty")


class NoteTooLong(AppError):
    """An annotator note longer than the most allowed."""

    def __init__(self, length: int, maximum: int) -> None:
        super().__init__("note_too_long", {"length": length, "max": maximum})


class NoteNotFound(AppError):
    """The project has no annotator note with the id."""

    def __init__(self, note_id: int) -> None:
        super().__init__("note_not_found", {"note": note_id})


class ViewNameEmpty(AppError):
    """A view name with nothing in it but spaces."""

    def __init__(self) -> None:
        super().__init__("view_name_empty")


class ViewNameTooLong(AppError):
    """A view name longer than the most allowed."""

    def __init__(self, length: int, maximum: int) -> None:
        super().__init__("view_name_too_long", {"length": length, "max": maximum})


class ViewNameTaken(AppError):
    """Another view of the project already has the name."""

    def __init__(self, name: str) -> None:
        super().__init__("view_name_taken", {"name": name})


class ViewNotFound(AppError):
    """The project has no view with the id."""

    def __init__(self, view_id: str) -> None:
        super().__init__("view_not_found", {"view": view_id})
