import hashlib
import json
import zipfile
from functools import partial

import pytest
from tests.continuous_learning.archive.conftest import VIDEO_BYTES, VIDEO_ID

from continuous_learning.archive import contents, importer
from continuous_learning.archive.importer import (
    NAME_TRIES,
    ArchiveImport,
    check_room,
    create_project,
    free_name,
    import_archive,
    missing_images,
    missing_weights,
)
from continuous_learning.archive.reader import ArchiveManifest, read_manifest
from continuous_learning.archive.writer import ArchiveOptions, write_archive
from continuous_learning.core import disk_space
from continuous_learning.core.errors_archive import (
    ArchiveDamaged,
    ArchiveFileTooLarge,
    ArchiveNewerFormat,
)
from continuous_learning.core.errors_projects import DiskSpaceLow, NameTaken, TypeUnknown
from continuous_learning.core.workspace import Workspace
from continuous_learning.labeling.boxes.boxes import BoxInput
from continuous_learning.projects import projects as projects_module
from continuous_learning.projects.image_records import Candidate
from continuous_learning.projects.projects import Projects


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def no_progress(*_):
    return None


def never():
    return False


def labels_of(folder):
    return {path.name: read(path) for path in sorted((folder / "labels").glob("*.json"))}


def run_ids(folder):
    return sorted(path.stem for path in (folder / "models" / "runs").glob("*.json"))


def store_files(root):
    return sorted(path.relative_to(root).as_posix() for path in (root / "store").rglob("*") if path.is_file())


def test_round_trip_gives_the_same_labels_classes_check_set_and_measure(kit, tmp_path):
    write_archive(kit.projects, kit.pid, tmp_path / "a.zip", ArchiveOptions(weights=True))
    before = {project.id for project in kit.projects.list_projects()}
    report = import_archive(kit.projects, tmp_path / "a.zip", no_progress, never)
    assert report.project not in before and report.name == "Flowers (2)"
    old, new = kit.project_dir, kit.projects.path_of(report.project)
    (old_job,), (new_job,) = run_ids(old), run_ids(new)
    assert new_job != old_job  # the job counter of the workspace gave a new id: nothing collides
    renamed = {
        name: json.loads(json.dumps(label).replace(f'"{old_job}"', f'"{new_job}"'))
        for name, label in labels_of(old).items()
    }
    assert labels_of(new) == renamed
    original, imported = kit.projects.get(kit.pid), kit.projects.get(report.project)
    assert imported.classes == original.classes and imported.types == original.types
    for name in ("models/m1/check.json", "models/m1/support.json"):
        assert read(new / name) == read(old / name)
    answers = (old / "models/m1/answers.json").read_text(encoding="utf-8")
    assert read(new / "models/m1/answers.json") == json.loads(answers.replace(f'"{old_job}"', f'"{new_job}"'))
    card = read(new / "models/m1/card.json")
    assert card["measure"] == read(old / "models/m1/card.json")["measure"] and card["job"] == new_job
    assert read(new / "models/runs" / f"{new_job}.json")["job"] == new_job
    assert (new / "models/m1/head.npz").read_bytes() == (old / "models/m1/head.npz").read_bytes()
    assert report.restored["labels"] == 36 and report.restored["references"] == 2
    assert report.restored["versions"] == 1 and report.restored["runs"] == 1 and report.restored["tags"] == 1
    assert "weights_missing" not in report.skipped and "images_missing" not in report.skipped
    assert kit.projects.busy_reason(report.project) is None


def test_a_file_naming_no_job_is_written_as_the_archive_holds_it_and_nothing_else_stays(kit, tmp_path):
    write_archive(kit.projects, kit.pid, tmp_path / "a.zip")
    with zipfile.ZipFile(tmp_path / "a.zip") as archive:
        names = [name for name in archive.namelist() if name.startswith("project/labels/")]
        held = {name.removeprefix("project/"): archive.read(name) for name in names}
    report = import_archive(kit.projects, tmp_path / "a.zip", no_progress, never)
    new = kit.projects.path_of(report.project)
    unchanged = {relative: data for relative, data in held.items() if b'"j0' not in data}
    assert unchanged and all((new / relative).read_bytes() == data for relative, data in unchanged.items())
    staged = sorted(path.name for path in (new / "labels").iterdir())
    assert staged == sorted(name.split("/")[1] for name in held)


def test_round_trip_keeps_several_classes_per_image_and_none_of_these(auto_kit, colour_image, tmp_path):
    kit = auto_kit
    pid = kit.projects.create("Scenes", multi_label=True).id
    sky, tree = (kit.classes.add(pid, name).id for name in ("Sky", "Tree"))
    paths = [colour_image(tmp_path / f"{n}.png", n, n) for n in range(2)]
    kit.images.ingest(pid, [Candidate(path, path.name, "src") for path in paths], no_progress, never)
    both, none = sorted(kit.images.load(pid))
    kit.labels.set_classes(pid, both, [sky, tree], 0)
    kit.labels.set_classes(pid, none, [], 0)
    write_archive(kit.projects, pid, tmp_path / "a.zip", ArchiveOptions())
    report = import_archive(kit.projects, tmp_path / "a.zip", no_progress, never)
    assert kit.projects.get(report.project).multi_label is True and report.restored["labels"] == 2
    assert [item.class_id for item in kit.labels.get(report.project, both).image_classes] == [sky, tree]
    back = kit.labels.get(report.project, none)
    assert (back.image_classes, back.complete) == ((), True)


def test_the_stored_map_stays_out_and_an_older_archive_with_it_still_imports(kit, tmp_path, monkeypatch):
    stored = kit.project_dir / "curation" / "map-fp.npz"
    stored.parent.mkdir(exist_ok=True)
    stored.write_bytes(b"map")
    write_archive(kit.projects, kit.pid, tmp_path / "a.zip")
    with zipfile.ZipFile(tmp_path / "a.zip") as archive:
        assert "project/curation/map-fp.npz" not in archive.namelist()
    report = import_archive(kit.projects, tmp_path / "a.zip", no_progress, never)
    assert not (kit.projects.path_of(report.project) / "curation" / "map-fp.npz").exists()
    monkeypatch.setattr(contents, "is_map_file", lambda relative: False)  # as archives were written before
    write_archive(kit.projects, kit.pid, tmp_path / "old.zip")
    report = import_archive(kit.projects, tmp_path / "old.zip", no_progress, never)
    assert (kit.projects.path_of(report.project) / "curation" / "map-fp.npz").read_bytes() == b"map"


def test_the_imported_project_file_is_read_even_with_the_stamp_create_left(kit, tmp_path, monkeypatch):
    write_archive(kit.projects, kit.pid, tmp_path / "a.zip", ArchiveOptions())
    monkeypatch.setattr(projects_module, "file_stamp", lambda info: (1, 1))
    report = import_archive(kit.projects, tmp_path / "a.zip", no_progress, never)
    assert kit.projects.get(report.project).classes == kit.projects.get(kit.pid).classes


def test_versions_and_retired_numbers_are_kept_so_no_number_is_given_again(kit, tmp_path):
    retired = {"format_version": 1, "largest": 7}
    (kit.project_dir / "models" / "retired.json").write_text(json.dumps(retired), encoding="utf-8")
    write_archive(kit.projects, kit.pid, tmp_path / "a.zip")
    report = import_archive(kit.projects, tmp_path / "a.zip", no_progress, never)
    new = kit.projects.path_of(report.project)
    assert read(new / "models" / "retired.json") == retired
    assert (new / "models" / "m1" / "card.json").is_file()
    assert report.skipped["weights_missing"] == 1  # exported without weights


def test_into_another_workspace_without_images_the_report_says_they_are_missing(kit, tmp_path):
    write_archive(kit.projects, kit.pid, tmp_path / "a.zip")
    with Workspace.open(tmp_path / "other") as workspace:
        projects = Projects(workspace)
        report = import_archive(projects, tmp_path / "a.zip", no_progress, never)
        assert report.project == "p0001" and report.name == "Flowers"
        assert report.restored["images"] == 0
        assert report.skipped["images_missing"] == len(kit.images.load(kit.pid))


def test_images_come_with_the_archive_into_another_store(kit, tmp_path):
    write_archive(kit.projects, kit.pid, tmp_path / "a.zip", ArchiveOptions(images=True))
    with Workspace.open(tmp_path / "other") as workspace:
        report = import_archive(Projects(workspace), tmp_path / "a.zip", no_progress, never)
        assert report.restored["images"] == len(kit.images.load(kit.pid))
        assert store_files(workspace.root) == store_files(kit.scheduler.workspace.root)


def test_an_image_damaged_on_the_disk_is_left_out_and_said_damaged_not_missing(kit, tmp_path):
    damaged = sorted((kit.scheduler.workspace.root / "store").glob("*/*.*"))[0]
    damaged.write_bytes(damaged.read_bytes()[:100])
    write_archive(kit.projects, kit.pid, tmp_path / "a.zip", ArchiveOptions(images=True))
    with Workspace.open(tmp_path / "other") as workspace:
        report = import_archive(Projects(workspace), tmp_path / "a.zip", no_progress, never)
        assert report.restored["images"] == len(kit.images.load(kit.pid)) - 1
        assert report.skipped["image_damaged"] == 1 and "images_missing" not in report.skipped


def test_a_refused_archive_changes_nothing(kit, tmp_path):
    write_archive(kit.projects, kit.pid, tmp_path / "a.zip", ArchiveOptions(images=True))
    with zipfile.ZipFile(tmp_path / "a.zip") as source, zipfile.ZipFile(tmp_path / "bad.zip", "w") as target:
        for info in source.infolist():
            data = source.read(info)
            target.writestr(info, data + b" " if info.filename.startswith("project/labels/") else data)
    with Workspace.open(tmp_path / "other") as workspace:
        projects = Projects(workspace)
        with pytest.raises(ArchiveDamaged):
            import_archive(projects, tmp_path / "bad.zip", no_progress, never)
        assert projects.list_projects() == [] and store_files(workspace.root) == []


def free_space(monkeypatch, free):
    usage = lambda _: type("Usage", (), {"free": free})  # noqa: E731
    monkeypatch.setattr(disk_space.shutil, "disk_usage", usage)


def test_an_archive_larger_than_the_free_space_is_refused_before_it_writes(kit, tmp_path, monkeypatch):
    write_archive(kit.projects, kit.pid, tmp_path / "a.zip", ArchiveOptions(images=True))
    free_space(monkeypatch, disk_space.MIN_FREE_BYTES + 10)
    with Workspace.open(tmp_path / "other") as workspace:
        projects = Projects(workspace)
        with pytest.raises(DiskSpaceLow):
            import_archive(projects, tmp_path / "a.zip", no_progress, never)
        assert projects.list_projects() == [] and store_files(workspace.root) == []


def test_images_already_in_the_store_need_no_room(kit, tmp_path, monkeypatch):
    write_archive(kit.projects, kit.pid, tmp_path / "a.zip", ArchiveOptions(images=True))
    manifest = read_manifest(tmp_path / "a.zip")
    project = sum(entry.size for name, entry in manifest.files.items() if name.startswith("project/"))
    free_space(monkeypatch, disk_space.MIN_FREE_BYTES + project)
    check_room(tmp_path / "a.zip", kit.scheduler.workspace.root, manifest)  # the images are in this store
    with pytest.raises(DiskSpaceLow):
        check_room(tmp_path / "a.zip", tmp_path / "empty", manifest)


def test_a_json_file_too_large_to_read_is_refused(kit, tmp_path, monkeypatch):
    write_archive(kit.projects, kit.pid, tmp_path / "a.zip")
    monkeypatch.setattr(importer, "TEXT_MAX", 10)
    with pytest.raises(ArchiveFileTooLarge) as refused:
        check_room(tmp_path / "a.zip", tmp_path / "empty", read_manifest(tmp_path / "a.zip"))
    assert refused.value.params["file"].startswith("project/")
    assert refused.value.params["file"].endswith(".json")


def test_a_json_file_that_inflates_is_read_only_up_to_the_limit(tmp_path, monkeypatch):
    path = tmp_path / "bomb.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("project/notes_big.json", "[" + "1000," * 300_000 + "1]")
        archive.writestr("project/small.json", "[1]")
    monkeypatch.setattr(importer, "TEXT_MAX", 1024**2)
    with zipfile.ZipFile(path) as archive:
        assert importer.read_text_member(archive, "project/small.json") == b"[1]"
        with pytest.raises(ArchiveFileTooLarge) as refused:
            importer.read_text_member(archive, "project/notes_big.json")
    assert refused.value.params == {"file": "project/notes_big.json", "max_mb": 1}


def tamper_images(project_dir):
    data = read(project_dir / "images.json")
    entry = next(iter(data["images"].values()))
    entry["ext"] = "/../../../secret.txt"
    (project_dir / "images.json").write_text(json.dumps(data), encoding="utf-8")


def tamper_card(project_dir):
    card = read(project_dir / "models/m1/card.json")
    card["artefact"]["files"] = ["../../../../secret.txt"]
    (project_dir / "models/m1/card.json").write_text(json.dumps(card), encoding="utf-8")


def test_a_card_spelled_in_upper_case_is_checked_too(kit, tmp_path):
    tamper_card(kit.project_dir)
    write_archive(kit.projects, kit.pid, tmp_path / "a.zip")
    card, upper = "project/models/m1/card.json", "project/models/m1/CARD.JSON"
    with zipfile.ZipFile(tmp_path / "a.zip") as source, zipfile.ZipFile(tmp_path / "b.zip", "w") as target:
        for name in source.namelist():
            data = source.read(name)
            if name == "manifest.json":
                data = data.replace(card.encode(), upper.encode())
            target.writestr(upper if name == card else name, data)
    with Workspace.open(tmp_path / "other") as workspace, pytest.raises(ArchiveDamaged):
        import_archive(Projects(workspace), tmp_path / "b.zip", no_progress, never)


@pytest.mark.parametrize("tamper", [tamper_images, tamper_card])
def test_an_archive_naming_files_outside_their_folders_is_refused(kit, tmp_path, tamper):
    tamper(kit.project_dir)
    write_archive(kit.projects, kit.pid, tmp_path / "a.zip")
    with Workspace.open(tmp_path / "other") as workspace:
        projects = Projects(workspace)
        with pytest.raises(ArchiveDamaged):
            import_archive(projects, tmp_path / "a.zip", no_progress, never)
        assert projects.list_projects() == []


def rewrite(source_path, target_path, member, change):
    """Copy an archive with one project file changed and its manifest entry measured again."""
    with zipfile.ZipFile(source_path) as source:
        data = change(source.read(member))
        manifest = json.loads(source.read("manifest.json"))
        for entry in manifest["files"]:
            if entry["path"] == member:
                entry.update(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data))
        with zipfile.ZipFile(target_path, "w") as target:
            for name in source.namelist():
                body = {member: data, "manifest.json": json.dumps(manifest).encode()}.get(name)
                target.writestr(name, source.read(name) if body is None else body)


def set_value(key, value, raw):
    return json.dumps({**json.loads(raw), key: value}).encode()


def nested(_):
    return b"[" * 300_000 + b"]" * 200_000


@pytest.mark.parametrize(
    ("member", "change", "error"),
    [
        ("project/project.json", partial(set_value, "types", ["classification", "nope"]), TypeUnknown),
        ("project/tasks.json", partial(set_value, "tasks", [{"id": "x", "images": 5}]), ArchiveDamaged),
        ("project/tasks.json", partial(set_value, "next_id", "a"), ArchiveDamaged),
        ("project/tasks.json", partial(set_value, "next_id", 10**400), ArchiveDamaged),
        ("project/tasks.json", partial(set_value, "next_id", 2**60), ArchiveDamaged),
        ("project/tasks.json", nested, ArchiveDamaged),
        ("project/images.json", nested, ArchiveDamaged),
    ],
)
def test_a_project_file_the_app_could_not_read_is_refused_before_anything_is_written(
    kit, tmp_path, member, change, error
):
    tasks = {"format_version": 1, "next_id": 1, "tasks": []}
    (kit.project_dir / "tasks.json").write_text(json.dumps(tasks), encoding="utf-8")
    write_archive(kit.projects, kit.pid, tmp_path / "a.zip")
    rewrite(tmp_path / "a.zip", tmp_path / "b.zip", member, change)
    with Workspace.open(tmp_path / "other") as workspace:
        projects = Projects(workspace)
        with pytest.raises(error):
            import_archive(projects, tmp_path / "b.zip", no_progress, never)
        assert projects.list_projects() == []


@pytest.mark.parametrize("videos", [False, True])
def test_the_frames_keep_their_video_with_or_without_the_original(video_kit, tmp_path, videos):
    write_archive(video_kit.projects, video_kit.pid, tmp_path / "a.zip", ArchiveOptions(videos=videos))
    with Workspace.open(tmp_path / "other") as workspace:
        projects = Projects(workspace)
        report = import_archive(projects, tmp_path / "a.zip", no_progress, never)
        folder = projects.path_of(report.project) / "videos"
        assert read(folder / f"{VIDEO_ID}.json")["file"] == f"{VIDEO_ID}.mp4"
        kept = folder / f"{VIDEO_ID}.mp4"
        assert (kept.read_bytes() == VIDEO_BYTES) if videos else not kept.exists()
        assert report.skipped.get("videos") == (None if videos else 1)
        old = read(video_kit.project_dir / "images.json")["images"]
        new = read(projects.path_of(report.project) / "images.json")["images"]
    fields = ("group", "video", "frame", "time")
    frames = {key: [entry.get(name) for name in fields] for key, entry in old.items() if "video" in entry}
    assert len(frames) == 2
    assert {key: [new[key].get(name) for name in fields] for key in frames} == frames


def test_a_video_description_naming_a_file_elsewhere_is_refused(video_kit, tmp_path):
    write_archive(video_kit.projects, video_kit.pid, tmp_path / "a.zip")
    member = f"project/videos/{VIDEO_ID}.json"
    rewrite(tmp_path / "a.zip", tmp_path / "b.zip", member, partial(set_value, "file", "../../x.mp4"))
    with Workspace.open(tmp_path / "other") as workspace:
        projects = Projects(workspace)
        with pytest.raises(ArchiveDamaged):
            import_archive(projects, tmp_path / "b.zip", no_progress, never)
        assert projects.list_projects() == []


def test_a_newer_format_changes_nothing(kit, tmp_path):
    write_archive(kit.projects, kit.pid, tmp_path / "a.zip")
    with zipfile.ZipFile(tmp_path / "a.zip") as source, zipfile.ZipFile(tmp_path / "new.zip", "w") as target:
        for info in source.infolist():
            data = source.read(info)
            if info.filename == "manifest.json":
                data = json.dumps({**json.loads(data), "format_version": 99}).encode()
            target.writestr(info, data)
    count = len(kit.projects.list_projects())
    with pytest.raises(ArchiveNewerFormat):
        import_archive(kit.projects, tmp_path / "new.zip", no_progress, never)
    assert len(kit.projects.list_projects()) == count


def test_a_cancel_leaves_no_project_and_no_new_image(kit, tmp_path):
    write_archive(kit.projects, kit.pid, tmp_path / "a.zip", ArchiveOptions(images=True))
    with Workspace.open(tmp_path / "other") as workspace:
        projects = Projects(workspace)
        phases = []
        progress = lambda done, total, phase: phases.append(phase)  # noqa: E731
        cancelled = lambda: phases.count("images") >= 3  # noqa: E731
        assert import_archive(projects, tmp_path / "a.zip", progress, cancelled) is None
        assert {"check", "project", "images"} <= set(phases)
        assert projects.list_projects() == [] and store_files(workspace.root) == []
        assert not projects.busy_reason("p0001")


def test_an_import_stopped_to_go_on_later_keeps_its_stored_images_and_the_next_attempt_ends_it(kit, tmp_path):
    write_archive(kit.projects, kit.pid, tmp_path / "a.zip", ArchiveOptions(images=True))
    with Workspace.open(tmp_path / "other") as workspace:
        projects = Projects(workspace)
        phases = []
        progress = lambda done, total, phase: phases.append(phase)  # noqa: E731
        cancelled = lambda: phases.count("images") >= 3  # noqa: E731
        assert import_archive(projects, tmp_path / "a.zip", progress, cancelled, goes_on=lambda: True) is None
        assert projects.list_projects() == [] and len(store_files(workspace.root)) >= 3  # some read ahead
        report = import_archive(projects, tmp_path / "a.zip", no_progress, never)
        assert report.restored["images"] == len(kit.images.load(kit.pid))
        assert store_files(workspace.root) == store_files(kit.scheduler.workspace.root)


def broken(*_):
    raise OSError("disk")


def test_a_failure_removes_what_was_written(kit, tmp_path, monkeypatch):
    write_archive(kit.projects, kit.pid, tmp_path / "a.zip")
    with Workspace.open(tmp_path / "other") as workspace:
        projects = Projects(workspace)
        monkeypatch.setattr(ArchiveImport, "store_files", broken)
        with pytest.raises(OSError):
            import_archive(projects, tmp_path / "a.zip", no_progress, never)
        assert projects.list_projects() == [] and not any((workspace.root / "tmp").iterdir())


def test_free_name_adds_a_number_to_a_taken_name_and_keeps_the_length_limit(kit):
    assert free_name(kit.projects, "flowers") == "flowers (2)"
    assert free_name(kit.projects, "  ") == "Project"
    assert len(free_name(kit.projects, "x" * 200)) == 80


def test_free_name_drops_invisible_characters_and_never_gives_only_dots(kit):
    assert free_name(kit.projects, "a\u202eb\u200b") == "ab"
    assert free_name(kit.projects, "..") == "Project"
    assert free_name(kit.projects, "\u202e") == "Project"
    assert free_name(kit.projects, "." * 80 + "a") == "Project"


def test_an_archive_name_with_an_invisible_character_gets_a_clean_name(kit):
    manifest = ArchiveManifest({"project": {"name": "a\u202eb"}}, {})
    _, name = create_project(kit.projects, manifest)
    assert name == "ab"


def test_free_name_treats_a_decomposed_name_as_the_same_name(kit):
    kit.projects.create("A\u00e7\u00e3o")
    decomposed = "Ac\u0327a\u0303o"
    chosen = free_name(kit.projects, decomposed)
    assert chosen == decomposed + " (2)"
    kit.projects.create(chosen)


def test_create_project_gives_up_when_every_chosen_name_is_taken(kit, monkeypatch):
    calls = []

    def taken(name, *_args, **_kwargs):
        calls.append(name)
        raise NameTaken(name)

    monkeypatch.setattr(kit.projects, "create", taken)
    with pytest.raises(NameTaken):
        create_project(kit.projects, ArchiveManifest({"project": {"name": "x"}}, {}))
    assert len(calls) == NAME_TRIES


@pytest.mark.parametrize("step", ["mark_busy", "report_of"])
def test_a_failure_before_or_after_the_files_leaves_no_project(kit, tmp_path, monkeypatch, step):
    write_archive(kit.projects, kit.pid, tmp_path / "a.zip")
    before = sorted(project.id for project in kit.projects.scan().projects)
    if step == "mark_busy":
        monkeypatch.setattr(kit.projects, "mark_busy", broken)
    else:
        monkeypatch.setattr(importer, "report_of", broken)
    with pytest.raises(OSError):
        import_archive(kit.projects, tmp_path / "a.zip", no_progress, never)
    assert sorted(project.id for project in kit.projects.scan().projects) == before


def test_an_empty_project_misses_no_weights_and_no_images(tmp_path):
    assert missing_weights(tmp_path) == 0
    assert missing_images(tmp_path, tmp_path) == (0, 0)


def test_a_missing_mask_counts_as_missing_once_the_image_is_restored(tmp_path):
    image, mask = "aa" + "1" * 14, "bb" + "1" * 14
    (tmp_path / "store" / "aa").mkdir(parents=True)
    (tmp_path / "store" / "aa" / f"{image}.png").write_bytes(b"x")
    entry = {"ext": ".png", "masks": [{"id": mask, "ext": ".png"}]}
    records = {"format_version": 1, "images": {image: entry}}
    (tmp_path / "images.json").write_text(json.dumps(records), encoding="utf-8")
    assert missing_images(tmp_path, tmp_path) == (1, 1)


def list_while_importing(projects, seen, done, total, phase):
    if phase in ("project", "images"):
        seen.append(projects.list_projects())


def test_no_project_is_listed_until_every_file_is_written(kit, tmp_path):
    write_archive(kit.projects, kit.pid, tmp_path / "a.zip", ArchiveOptions(images=True))
    with Workspace.open(tmp_path / "other") as workspace:
        projects = Projects(workspace)
        seen = []
        report = import_archive(
            projects, tmp_path / "a.zip", partial(list_while_importing, projects, seen), never
        )
        assert seen and all(listed == [] for listed in seen)
        assert [project.id for project in projects.list_projects()] == [report.project]
        assert not any((workspace.root / "tmp").iterdir())


def test_the_boxes_of_a_track_keep_their_track_and_their_mark(video_kit, tmp_path):
    kit = video_kit
    kit.projects.add_type(kit.pid, "detection")
    walker = kit.classes.add(kit.pid, "Walker", annotation_type="detection").id
    first = sorted(kit.images.load(kit.pid))[0]
    kit.labels.set_boxes(kit.pid, first, [BoxInput(None, walker, [0.1, 0.1, 0.5, 0.5], track=7)], 0)
    path = kit.labels.path_of(kit.pid, first)
    stored = read(path)
    stored["types"]["detection"]["objects"][0]["interpolated"] = True
    path.write_text(json.dumps(stored), encoding="utf-8")
    write_archive(kit.projects, kit.pid, tmp_path / "a.zip", ArchiveOptions())
    report = import_archive(kit.projects, tmp_path / "a.zip", no_progress, never)
    box = kit.labels.get(report.project, first, annotation_type="detection").objects[0]
    assert (box["track"], box["interpolated"]) == (7, True)
