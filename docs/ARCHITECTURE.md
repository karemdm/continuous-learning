# Architecture

Design of Continuous Learning: components, on-disk data, model versions, job queue, worker protocol, API,
frontend, performance budgets, install extras, testing and CI. Evidence is in [RESEARCH.md](RESEARCH.md),
user-facing behaviour in [UX.md](UX.md), models, families and evaluation in [models/](models/README.md). The documents describe what the application does today.

Naming: product **Continuous Learning**, repository `continuous-learning`, Python package
`continuous_learning`, CLI `continuous-learning` (alias `cl`), environment variables `CONTINUOUS_LEARNING_*`,
default port **8095** (tests use 8096), workspace `~/.continuous-learning`.

**Tags**: [Fact] read at a source; [Estimate] order of magnitude, to be replaced by a `bench` measure.

---

## 1. Principles

1. **Memory + head, not retraining.** Frozen backbone, cached embeddings, a head that refits fast enough to
   update on every label. Fine-tuning is optional.
2. **Any machine.** GPU first (CUDA, MPS where available), CPU also supported. The server chooses the device (cuda > mps > cpu)
   **per job** and recorded in the job and model card, never in the project config.
3. **Light core.** The server never imports torch. Heavy work runs in subprocess workers.
4. **Nothing promotes itself.** A model version becomes current only by an explicit user action.
5. **Provenance on every label.** What a person saw and confirmed is trusted; what a model guessed is not.
6. **Honest numbers.** Every metric carries n and an interval; below the floors the answer is "Not enough data".
7. **Files are the database.** JSON and NumPy on disk, atomic writes, `format_version` everywhere; caches are
   always disposable.
8. **Standard formats in and out.** ImageFolder, CSV, COCO, YOLO, mask PNG, ONNX are general features of the app.

---

## 2. Components

```mermaid
flowchart TB
  UI["Browser<br/>ES modules"]
  GRD["LocalOnly guard"]
  API["FastAPI<br/>thin routers"]
  DOM["Domain<br/>projects, labels,<br/>memory, rounds"]
  REG["Registry<br/>model versions"]
  JOB["Light jobs<br/>threads"]
  SCH["Queue<br/>lanes, priority"]
  RUN["Worker runner<br/>subprocess"]
  WRK["ML workers<br/>JSON lines"]
  PY["ML Python<br/>torch, timm"]
  DISK[("Workspace<br/>JSON, npy, png")]
  KEY["Keyring"]
  UI --> GRD --> API
  API --> DOM
  API --> REG
  API --> SCH
  SCH --> JOB
  SCH --> RUN
  JOB --> DOM
  RUN --> WRK
  WRK --> PY
  DOM --> DISK
  REG --> DISK
  WRK --> DISK
  RUN --> KEY
```

Arrows mean "calls or uses". Rules that shape the design:

- Routers hold no logic: they validate, call the domain or submit a job.
- **Labels are always editable.** A job reads a snapshot (it records `support_fp` at start) and its result is
  marked `stale` if the support changed. Only structural operations (delete project or images, change the class
  set, delete a model) answer 409 while a job is active.
- Workers are never launched directly by a route. Everything goes through the queue.
- One instance per workspace: `workspace.lock` (PID + start time, and the port of a server, so a command tells
  where the app answers; orphan lock detected with `psutil`). The server
  listens on `127.0.0.1` only; `LocalOnly` rejects foreign `Host` and `Origin` (403 `host_not_allowed` /
  `origin_not_allowed`), and any request to `/api/` that the browser marks as cross-site or same-site
  (`Sec-Fetch-Site`), so another page cannot make the server read through an `<img>`.
- Every answer carries the security headers of `web/headers.py`: a Content-Security-Policy that allows scripts,
  styles and requests only from the server (images also from `data:` and `blob:`) and no framing, `X-Frame-Options:
  DENY`, `nosniff`, `Referrer-Policy: same-origin` (`no-referrer` would send `Origin: null` on the app's own
  changes, which `LocalOnly` refuses), and `Cross-Origin-Resource-Policy` / `Cross-Origin-Opener-Policy:
  same-origin` (another site can neither embed an image or an API answer nor keep a handle on a window of the
  app). The interface has no inline script or style attribute: `el()` sets `style`
  through the CSSOM.
- Errors are `{detail, code, params}` on the API and `error_code` / `error_params` on jobs; the UI translates
  the code.
- Folder import, export and labelled import take a path typed by the user; the server resolves it
  (`expanduser`, `resolve`) and checks that it exists, with no allowed root. Restricting paths to roots chosen in
  the UI (refusing `..` and symlinks that escape) is pending.

### 2.1 The loop

```mermaid
sequenceDiagram
  actor P as Person
  participant UI as Browser
  participant API as FastAPI
  participant MEM as Memory
  participant Q as Queue
  participant W as Worker
  P->>UI: import images
  UI->>API: POST images
  API->>Q: ingest, embed
  Q->>W: embed
  W-->>API: npy segments
  P->>UI: label 10 to 30
  UI->>API: PUT label
  API->>MEM: refit head
  MEM-->>UI: suggestions
  P->>UI: accept or correct
  UI->>API: PUT label (rev)
  P->>UI: Save version
  API->>Q: fit, verdict
  Q-->>UI: candidate + verdict
  P->>UI: Make current
```

### 2.2 Code layout

The code under `src/continuous_learning/` is organised by functionality:

| Package | What it holds |
|---|---|
| `core/` | `config`, `errors` (and `errors_<area>`), `storage` (atomic JSON), `workspace`, `system_folders`, `scheduler` (the job queue), `download` (the streamed, guarded download) |
| `projects/` | `projects`, `classes`, `annotation_types`, `tasks`, `image_records` (what `images.json` holds), `segmentation_merge` |
| `labeling/` | `labels`, `review`; `classes/` (the label index, queries, suggestions and review of classes); `boxes/` (`boxes`, `review`, `batch`, `accept`, `status`, `answers`, `labels`); `shapes/` (`shapes`, `geometry`, `answers`, `labels`, `pixels`, `imports`, and the masks: `mask_files`, `mask_parts`, `mask_answer`, `mask_review`); `checks/` (the geometry checks: `issues`, `box_checks`, `shape_checks`, `scan`) |
| `data/` | `examples`, `groups` (near-duplicate groups); `media/` (`images`, `thumbnails`, `masks`, `image_trash`, the image store and ingest); `formats/` (one module per format, which reads and writes it: `coco`, `cvat`, `yolo`, `voc`, `labelme`, `masks`; `box_scan` and `shape_scan` hold what a reader found, `boxes` and `shapes` the export of each type); `export/` (`dataset_export`, `plan`, `files`, `manifest`, `split`, `split_preview`, `training_set`, `training_boxes`, `training_masks`, `training_manifest`) |
| `data/importing/` | `jobs` (the `import_images` job), `reference_split`, and one folder per task: `classification/` (`labeled_*`), `detection/` (`box_*`), `segmentation/` (`shape_*`, `mask_import`) |
| `ml/` | `core/` (worker runner and protocol, split, the shared training run, caches); `catalog/` (families, components, weights); `envs/` (device probe and ML environments); `embeddings/` (embeddings, heads, `ranking`); `learning/` (`learn`, `run`, `state`, `auto_learn*`); `detection/` (`detect`, `choice`, `state`, `card`, `measure`, `predict`, `finetune*`, `box_*`); `segmentation/` (`segment`, `state`, `card`, `measure`, `predict`, `derived`, `sam*`, `mask_*`, `region_*`); `anomaly/` (`anomaly`, `learn`, `run`, `choice`, `scores`, `order`, `parts`); `measure/` (`measure`, `boxes`, `masks`, `regions`, `compare*`); `versions/` (`models`, `versions`, `promote`, `errors`, `model_export`, `export_description`, `version_set`); `workers/` (the only code that imports torch) |
| `archive/` | `manifest`, `contents`, `scrub`, `media`, `writer`, `reader`, `remap`, `importer`, `jobs`: a whole project, its images, labels and model versions, as one archive |
| `web/` | `app`, `pages`, `guard`, `errors`, `api/` (one folder per area: `images`, `imports`, `labels`, `models`, `projects`, `system`), `templates/`, `static/` |
| `cli_api/` | the commands that call the API from the terminal (7.1): `transport`, `runner`, `jobs` and one module per command |
| `i18n/` | the pt and en texts |
| top level | `cli.py`, `paths.py` and `__main__.py` |

A module inside a package does not repeat the name of the package (`ml/anomaly/learn.py`, not
`ml/anomaly/anomaly_learn.py`); a prefix stays where it names something narrower than the package
(`data/formats/box_scan.py`, `labeling/shapes/mask_review.py`).

The packages are layers, from the bottom: `core` (with `paths.py`), `projects`, `labeling`, `data`, `ml`,
`archive`, `web`, `cli_api`, then the entry points `cli.py` and `__main__.py`. A module imports its own package
and the layers below it, never one above (`tests/rules/test_layers.py`), so the packages have no import cycle;
`core` uses nothing else of the application. Where a lower layer works with a store of a higher one (the tasks
and the label store with the image store, the annotation types with the label store), it names the methods it
uses in a small protocol and receives the store when the application starts. Each package has one subject, and
`tests/continuous_learning/` repeats the same folders.

---

## 3. Data model on disk

Root `~/.continuous-learning` (or `CONTINUOUS_LEARNING_HOME`). Every JSON file carries `format_version`; writes are
atomic (tmp + `os.replace`, retries with growing delay for antivirus or sync clients on Windows; a read refused for an instant by a replace is retried too); migrations only add fields.

Settings come from the environment (`core/config.py`): `CONTINUOUS_LEARNING_HOME`, `CONTINUOUS_LEARNING_PORT` (1024 to 65535), `CONTINUOUS_LEARNING_LANGUAGE` (`pt` or `en`) and `CONTINUOUS_LEARNING_ML_PYTHON` (the Python that runs the ML workers; by default the Python of the server, see section 10) `CONTINUOUS_LEARNING_TEST_FAMILIES` (`1` makes the screens offer the test families `fake-*`, for trying the app without a network; `GET /api/families` says so in `test_families`) and `CONTINUOUS_LEARNING_LOG_LEVEL` (`debug`, `info`, `warning` or `error`; `serve --log-level` overrides it) and `CONTINUOUS_LEARNING_CONTAINER` (`1` in the Docker image only: `serve --host 0.0.0.0` is refused without it, since the API has no authentication); an invalid value raises an `AppError` with a code (`invalid_port`, `invalid_workspace`, `invalid_language`, `invalid_log_level`). `serve` sends every log record to `<workspace>/logs/app.log` (rotated), one line each with the time, the level, the logger and the job being run (`core/logs.py`); the console shows the server's start and stop lines, the warnings and the errors, and every line only at the level `debug`; `GET /api/health` names the file in `log_file`. `storage.read_json` applies the migrations (version N to N+1) in memory and never rewrites the file; the caller backs it up and writes it back. A write that stays locked raises `write_failed`, a full disk `disk_full`. The data files of a project (`project.json`, `images.json`, `tasks.json`, the label files) and `queue.json` are written with `backup=True`: the copy being replaced stays as `<name>.bak`, and a read that finds the file damaged puts that copy back and keeps the damaged file as `<name>.damaged`. A project archive leaves both out.

**Workspace, projects and classes** (`core/workspace.py`, `projects/projects.py`, `projects/classes.py`):

- `Workspace.open(root)` creates `workspace.json` (`counters` holds one number per kind of id, written before the id is used, so an id is never reused) and takes `workspace.lock` (`pid`, `host`, `started` = process start time, `port` when the app is served). A lock of a missing process, of a PID that now has another start time, or an unreadable lock is an orphan and is taken over; a live owner (or a lock from another host, which cannot be checked) raises `workspace_in_use`. `close()` and the context manager release the lock.
- Project ids are `p0001`, `p0002`, ... from the counter `project`; they do not depend on the name. Names (projects, and classes inside a project) are trimmed, 1 to 80 characters and unique ignoring case and Unicode form (saved and compared in NFC, so `Ação` typed composed or with combining marks is one name; `name_empty`, `name_too_long`, `name_taken`); control characters, text-direction and other invisible format characters, and names made only of dots are refused (`name_invalid`); the description has up to 500 (`text_too_long`, like the instructions, a class description and a version note). A project has one or more annotation types (3.0); `classification`, `detection`, `instance_segmentation`, `semantic_segmentation` and `anomaly` can be chosen or added now, any other gives `type_unknown`.
- Changes of a project run under its in-process lock (`Projects.update`); creating and renaming also take a registry lock, because names are unique across projects. `Projects.mark_busy(id, reason)` and `clear_busy` are the hook of the job queue: deleting (or deleting a class of) a busy project gives `project_busy`. Delete moves the folder to `trash/<id>-<UTC time>/`; `Projects.restore` moves it back under its own id (the Trash page, `ml/core/project_trash.py`).
- Classes belong to an annotation type and live inside `project.json` (the order of the classes of one type is their display order; a class without `type` is a `classification` class). Ids are `c001`, `c002`, ... from `next_class`, one counter shared by the types, never reused in the project; names are unique inside a type. The colour is the first unused one of a fixed colour-blind-safe palette (`#rrggbb`), or one chosen by the user. Renaming, recolouring, reordering and adding are always allowed; deleting a class asks a label counter (`Classes(projects, count_labels)`, wired to `Labels.count_class`: a real count from the label index) and gives `class_in_use` when it has labels; renaming or recolouring never rewrites a label because labels hold the class id. The `key` (hotkey) of a class arrives with the annotation screen.

### 3.0 Annotation types (one project, several types)

A project is a dataset: its images are imported once and shared. What is annotated on them is chosen by
**annotation types** (*Type* in the interface, *Tipo* in Portuguese), the functionalities of
[models/](models/README.md): `classification`, `detection`, `segmentation`, `anomaly`. Classes, labels and (later) models and their versions belong to a type. Decisions:

- **The type id is the name of the functionality**, and a project has at most one type of each kind
  (`type_exists`). Two classification types on the same images would be two label sets with nothing to tell
  them apart in the interface; if that is ever needed, a second id (`classification-2`) can be added without
  touching the existing ids, which are plain strings everywhere.
- **Class ids are unique in the project**, from one counter shared by the types, so a class id alone names one
  class of one type (labels, exports and model cards never need the pair). Names are unique inside a type
  (`Crack` may exist in two types); the palette is assigned per type.
- **`classification`, `detection`, `segmentation` and `anomaly` are available**: `GET /api/types` lists every kind;
  adding or creating with another gives `type_unknown` (422). The data model, the label files, the index
  and the API are already per type, so masks plug in without a migration.
- **The Projects page reads one route**: `GET /api/project-cards` gives every project with its types (as
  `GET /api/projects/{id}/types`), its images and the reference images of its first type, so the list costs one request.
- **The anomaly type is an image-class type** (one class per image, the same label files, review bar and `suggestion_changed` guard as classification). Adding it (or creating a project with it) creates the reserved class **Normal** (fixed name, first, cannot be renamed, deleted or moved: `class_reserved`, 409; its colour can change) and a first defect class, free to rename, named in the language of the request (**Defect** in English, **Defeito** in Portuguese: `ui.class.default_defect`); more defect classes can be added, and every class but Normal means abnormal. The class JSON carries `reserved`. Learn (`ml/anomaly/learn.py`, its state in `ml/anomaly/learn_state.py`) needs 1 Normal image and suggests from 5 (`GET .../models` gives `reason` `need_normal` or `need_normal_for_suggestions` and `needed`; below 1 Learn gives `not_enough_normal`, 409). The job runs the worker of `ano-anomalydino` twice: `fit` builds the bank of the Normal images and scores each one leaving out its whole physical part (the import folder, when the Normal images span at least 5 folders and no folder holds half of them, joined with its near-duplicates; else the near-duplicates; else the image alone), then `predict` scores the defect images, the images kept to measure and the images nobody labelled. The levels are calibrated on the leave-one-out scores and the defect scores; the measure is the image AUROC with the shares at the threshold. Only the images nobody labelled get a suggestion (side and level; with several defect classes an abnormal one takes the class of its nearest labelled defect image on the global embedding the worker writes (`vectors.npy`, `normal_vectors.npy`), else the first, and is never Likely) and a score map in `models/m<N>/maps/<id>.npy`; the defect-labelled images, scored out of sample, keep their map too, so Check labels can show where they differ; `GET .../maps/{image_id}` gives it read only, on the fixed scale of the version, and refuses an image kept to measure (`no_anomaly_map`, 404, `reason` `kept_to_measure`).
- **Compatibility, no migration.** The workspaces of the released versions are read as they are:
  - `project.json`: the types are in `types`. Format 1 kept the (only) type in `tasks: ["classification"]`; that
    key is read as `types` and never written again, because *task* is the name of the image packages (3.0.1)
    (below). A class without `type` is a classification class; a class of another type carries `type`.
  - A label file keeps the shape of format 1 at its root, which is the block of `classification`; another type has
    the same block under `types.<type>` (3.2). Each type has its own `rev`.
  - **Format version by content**: a file is written as format 1 while it holds only classification (exactly what
    the released versions write and read; they take a missing `tasks` as classification) and as format 2 when it
    holds another type, which older versions refuse (`unsupported_format_version`) instead of dropping the
    block. Reading format 1 needs no change (the 1 to 2 migration of `storage.read_json` is the identity), so no
    file is rewritten or backed up. Tests read a workspace written by the released code
    (`tests/continuous_learning/fixtures/released_format_1`) and check that a write keeps its shape.
- **Removing a type** (`DELETE /api/projects/{id}/types/{type}`) empties its labels in every label file (classes,
  objects and suggestions; the `rev` goes on, so it is never reused) and deletes its classes; it cannot be undone,
  so a type with labels answers `type_has_labels` (409, with `count`) until the request sends `confirm=<count>`.
  A project keeps at least one type (`type_last`) and a project used by a job refuses it (`project_busy`).
- **Changing a type** (`POST /api/projects/{id}/types/{type}/change`, body `{type}`) puts another type in the same
  place with the same classes (Anomaly adds its reserved Normal, and leaves it behind when it changes). Only a type
  that holds no label, reference, suggestion or model version can change (`changeable` of the type; 409
  `type_not_empty` otherwise); images and tasks stay.

### 3.0.1 Tasks and jobs (image packages)

A project holds **tasks** (*Task* in every language) and each task is read in **jobs** (*Job*). They live in
`tasks.json` (`projects/tasks.py`), independent of the annotation types: a task holds images, a type says what is
annotated on them, and labels stay per image and per type. The jobs of the queue (section 5) are another thing.

- **Task**: every import or upload makes a new one, and every image of the project is in exactly one task. A
  duplicate (bytes the project already has) never enters a new task, and an import that adds nothing leaves no
  task: a task is never empty (the last image removed removes the task).
- **Job**: a chunk of fixed size. The images per job (`job_size`, 1 to 100000, empty for a single job with
  everything) are chosen when the task is created and never change; job *k* is `images[(k-1)*N : k*N]` of the
  task, computed on demand and never stored. The progress of a job is its images with a label in one annotation
  type, counted from the label index (no label file is read, also for 50,000 images).
- **Job state**: the person marks a job `new`, `in_progress` or `done` (`projects/task_edits.py`). The state
  is kept in the task by job number (`new` is not stored); deleting a job moves the later states up with the
  later jobs, and a state whose job no longer exists is dropped.
- **Task from images, moving images**: `POST .../tasks/from-images` makes a closed task of images the project
  already has (a selection, a filter result, a saved view) and `POST .../tasks/{tid}/images` moves images to the
  end of a task; in Data both are *Move to task* in the selection bar. The images leave the tasks they were in,
  and a task left without images is removed; the tasks receiving an upload stay open. Job states stay with their
  job number while the job exists.
- **Names**: `Task <n>` unless given, one more than the highest `Task <n>` in use; unique in the project ignoring
  case and Unicode form (NFC), 1 to 100 characters, no control or invisible characters (`task_name_empty`,
  `task_name_too_long`, `task_name_taken`, `name_invalid`). Ids are sequential (`next_id`) and never reused.
- **Open and closed**: a browser sends a big upload in batches. The first batch creates the task **open**
  (`open=true`), the next ones append to it with `task=<id>` while it is open, and the batch sent without `open`
  closes it. A closed task is fixed: appending gives `task_closed` and it cannot be reopened. An open task that is
  still open when another task is created, or that got no batch for 30 minutes (checked when the tasks are
  listed), was cut off: it is closed and marked `incomplete` (images may be missing).
- **Registration**: an import registers the images it added in its task while the project is still marked busy
  (`Images.ingest(finished=...)`), so a reader never sees them as unplaced; the job result has `task`
  (`id`, `name`, `images`, `open`; null when nothing was added). `Tasks.target` checks the name, the size and the
  task before the job is queued, so a bad request creates nothing; the checked target goes to the job.
- **Deleting a task, or one job of it**, moves its images to the image trash (`ImageTrash.move`, handed to
  `Tasks.delete` / `Tasks.delete_job` as `drop`): the labels and suggestions stay and the images can be restored; they
  are deleted for good only from the trash. The request must
  carry `confirm=<number of images>` or it answers `task_not_empty_confirm` / `job_not_empty_confirm` (409) with the
  count. Job *k* is always the *k*-th slice of the task, so the jobs after a deleted one move up by one number; a
  task left without images is removed. The plain removal of images from the Data grid (`DELETE .../images`) keeps
  the files, as before. Deleting a project only moves its folder to `trash/` and frees nothing, because it can be
  recovered, unless `?purge=true` is sent (`ml/core/purge.py`): then the folder is removed for good, the
  files of its images that no other project lists go (originals, masks, thumbnails), so do the embeddings and
  patch grids of its images, and the weights no remaining version uses are cleared (409 `cache_busy` while a
  job runs). A purge leaves what cannot be told apart by project: `cache/hf`, `cache/torch`, `cache/pip` and
  `cache/examples` (cleared by hand in Components and caches) and the upload staging folder `tmp/`; the garbage collection of the disk budget frees what no project lists.
- **Image trash** (`data/media/image_trash.py`, file `<project>/image_trash.json`, `data/media/image_trash_file.py`): `POST /projects/{id}/images/trash` moves images out of the index (their labels, suggestions and files stay; the removal listeners are not told, so the tasks are updated by the trash itself), `GET .../images/trash` lists them (`image_state: "trashed"`), `POST .../trash/restore` (ids, or none for all) puts each one back in the job it was in (`Tasks.places` keeps an image of that job that stayed; a task the move emptied is kept in the trash file and made again with its id, name, jobs and job states, `Tasks.put_back`; a task gone otherwise gives one new task), so no other job changes its images, and `POST .../trash/empty` (ids, or none for all) deletes them for good through the removal listeners (labels) and `ImageStore.free_unlisted` (files no project lists). The store counts the trash entries as images in use, so another project never frees their files, and `find` serves their thumbnails. `DELETE /projects/{id}/images` removes for good at once, and `?purge=true` also frees the files. Each change is refused with 409 `project_busy` while a job uses the project. `image_state` (`active | excluded | trashed`, constants in `image_records.py`) is the one field shared with the curation exclusions: an excluded image stays in the project, a trashed one keeps its exclusion, and only a removal for good forgets it.
- **Exclusions** (`data/media/exclusions.py`, file `<project>/exclusions.json`, `{image_id: {reason, by, when, role_before}}`): an excluded image stays in the project, its task and job, with its file, labels, suggestions and embeddings untouched, but is hidden from learning and measuring. The single rule is `ImageStore.active(project_id)` (every image except the excluded ones; `load` still gives all, `excluded` gives only those): the label queries and counts, the suggestions, the queues and exports built on them, and the data the learners read (anomaly, boxes, fine-tuning, segmentation) all read through it. `POST /projects/{id}/images/exclude` (`ids`, `reason`: duplicate, blurry, unusable, off_topic or other) and `POST .../images/restore` change it (both 409 `project_busy` while a job uses the project; `restore` without `ids` brings back every excluded image the project lists, of `task` when it is given); `GET .../images?image_state=excluded` lists the excluded images, every other list leaves them out, and each item carries `image_state`. Excluding frees nothing and deletes no label. An excluded image moved to the trash keeps its entry (the trash does not tell the removal listeners); deleting it for good removes the entry (`Exclusions.discard`, a removal listener). The image trash and the exclusions are the three states `active | excluded | trashed` of one field.
- **Tags** (`data/media/tags.py`, file `<project>/tags.json`, `{names: {key: name}, images: {image_id: [key]}}`): free words a person puts on images to find them again ("bad lighting", "supplier B"). Per project, up to 40 characters after spaces are trimmed and collapsed, case-insensitive (the key is the name folded to lower case; the first spelling is kept). A tag exists while some image has it. Tags never change what a model learns or measures: no learner, measure, count or queue reads them. `GET /projects/{id}/tags` (`{tags: [{name, images}]}`, sorted by name), `POST .../tags/add` and `POST .../tags/remove` (`{ids, tag}`, answer `{ids}`: the images that changed; ids the project does not list are ignored) and `PATCH .../tags` (`{tag, to}`, answer `{name, images}`; renaming to another tag joins the two; 404 `tag_not_found`); 422 `tag_name_empty`, `tag_name_too_long` or `tag_name_separator` (a name with `;`, the CSV export separator). They are allowed while a job uses the project. The trash keeps the tags of an image (and an image imported again has the same id, so the same tags); deleting it for good removes them (`Tags.discard`, a removal listener). `GET .../images?tag=night&tag=blurry&tag_mode=any|all` keeps the images with any (default) or all of the tags (case-insensitive, up to 20 tags of 200 characters or 422; an unknown tag matches nothing) and composes (AND) with every other filter, `ids` included; each item of the list carries its `tags` (names, sorted).
- **Flags and checks** (`data/media/image_marks.py`, file `<project>/marks.json`, `{flags: {image_id: {note, at}}, checked: {type: {image_id: {rev, at}}}}`): a flag ("fix later") with an optional one-line note (spaces collapsed, up to 200 characters or 422 `flag_note_too_long`) and "Checked": a second look confirmed the label of an image in an annotation type, with the time. A check keeps the `rev` of the label it confirmed, so any change to that label (a new class, boxes, a mask, a clear) makes the image read as not checked, and the next write drops the entry; the label history stays in the label file. Only labelled images can be checked. Flags and checks never change what a model learns or measures: no learner, measure or queue reads them. `POST /projects/{id}/flags/add` (`{ids, note}`) and `POST .../flags/remove` (`{ids}`), `POST .../types/{type}/checked/add` and `POST .../types/{type}/checked/remove` (`{ids}`); each answers `{ids}`, the images that changed. `GET .../types/{type}/marks` gives `{flagged, labeled, checked, not_checked, open_notes}` (`open_notes`: the images with an open annotator note in the type). They are allowed while a job uses the project; the trash keeps them and deleting an image for good removes them (`ImageMarks.discard`, a removal listener). `GET .../images?flagged=true|false&checked=true|false` keeps the flagged (or not) images and those whose label in the type of the list is checked (or not; with `state=labeled`, the labels still to check), composing (AND) with every other filter, and `open_notes=true|false` keeps the images with an open annotator note in the type of the list (or the others); each item carries its `flag` (`{note, at}` or null) and `checked_at`.
- **Annotator notes** (`data/media/image_notes.py`, file `<project>/notes.json`, `{next_id, notes: [{id, image, type, shape, text, author, created, resolved}]}`): a reason to come back to an image of an annotation type, or to one of its shapes (`shape`, null for the whole image), written while labelling. The text is one line (spaces collapsed, 1 to 500 characters, or 422 `note_empty` / `note_too_long`); ids are sequential in the project and never reused; `author` is `you`. A note is open until resolved. Notes never change what a model learns or measures, and no export writes them. `GET .../types/{type}/notes?image=&task=&job=&state=open|resolved|all` gives `{notes, open}` (each note with the file `name` of its image); `POST .../types/{type}/notes` (`{image, text, shape?}`) answers 201 with the note; `POST .../types/{type}/notes/{id}/resolve` (`{resolved: true|false}`) resolves it or opens it again (404 `note_not_found`). They are allowed while a job uses the project; the trash keeps them and deleting an image for good removes them (`ImageNotes.discard`).
- **Geometry checks** (`labeling/checks/`, ignores in `data/media/geometry_ignores.py`, file `<project>/geometry_ignores.json`, `{ignored: {type: {image_id: {object_id: {at}}}}}`): pure functions of the geometry of the stored objects, with no model and no class names. Boxes (`box_checks.py`): `tiny` (area under `min_area`, default 0.0005 = 0.05% of the image; a zero-area box is tiny), `duplicate` (two boxes of one class with an IoU above `duplicate_iou`, default 0.9, reported on the later box with `other` and `iou`), `inside` (a box fully inside another of the same class, a shared side counts; a pair that is already a duplicate is left to `duplicate`; `other` and `share`); a box on the image edge is no finding (the editor and the import clip boxes to the image). Polygons and masks (`shape_checks.py`): `tiny` (a polygon is its outer ring minus its holes, a mask its pixels), `self_intersection` (pairs of edges of a ring that cross or touch, edges sharing a vertex excluded; `crossings`) and `islands` (a mask with `island_count` or more connected parts, 4-connectivity, under `island_pixels` pixels, the largest part never counting; default 5 and 16; `tiny`, `parts`, `tiny_pixels`). Each issue has the stable object id of the label (`o3`), a `kind` and the numbers (`values`). The thresholds are parameters with named default constants (`labeling/checks/issues.py`). A check never changes a label and never blocks saving. `GET /projects/{id}/types/{type}/geometry-issues?min_area=&duplicate_iou=&edge_margin_px=&island_pixels=&island_count=&include_ignored=` gives `{limits, images: [{image_id, issues: [{object_id, kind, values, ignored}]}], image_count, issue_count}` for the labelled images of the type, in import order, leaving out the ignored objects unless `include_ignored=true`; a threshold out of range is 422. `POST .../geometry-issues/ignore` and `.../unignore` (`{image_id, object_id}`; 404 for an unknown project, type or image, 422 `invalid_request` when the label has no such object) answer `{changed}` and never touch the label; the ignore is kept per object, per type, and deleting the image for good removes it (`GeometryIgnores.discard`, a removal listener). Both routes are allowed while a job uses the project.
- **Views** (`data/media/saved_views.py`, file `<project>/views.json`, `{next, views: [{id, name, filter}]}`): filters of the Data page saved with a name. Names are per project, up to 60 characters after spaces are trimmed and collapsed, unique without regard to case (409 `view_name_taken`; 422 `view_name_empty` or `view_name_too_long`). The `filter` is `{kind, class_ids, level, include_reference, tags, tag_mode, search, marks}` (`marks`: `{flagged, checked, issues, notes}`, all off in a view saved without them); the server checks its shape (422 `invalid_request`) but never filters with it, and a view never changes what a model learns or measures. `GET /projects/{id}/views` (`{views}`, in the order saved), `POST .../views` (`{name, filter}`, 201, the view), `PATCH .../views/{view_id}` (`{name}`) and `DELETE .../views/{view_id}` (the view deleted); 404 `view_not_found`. Ids (`v001`...) are never given twice.
- **Curation findings** (`ml/curation/`, read only): the embed job writes `<project>/curation/findings.json` from the vectors it loaded for the groups (`duplicates`: the groups of `groups.json` with two or more images; `similar`: components at cosine 0.90 that join at least two duplicate groups, never larger than 50 images, larger ones only counted as `similar_skipped`). `GET /projects/{id}/curation/findings?type=` adds what is read now: each image's `role` (`taught`, `measure` or `unlabeled` in the type), its task and its `image_state`, and the **leaks**: a duplicate group with a taught image and an image kept to measure (excluded images do not count). The answer counts the groups of each check (`counts`) and their images (`images`) in the `task` asked; with `check` (`leaks`, `duplicates` or `similar`), `offset` and `limit` (50 by default, at most 200) it gives one page of that check's `groups` and `groups_total`, and the screen reads the next page as the list scrolls. `GET .../curation/findings/flags?ids=` (at most 500 ids) gives the leaks and duplicates each of those images is part of, the chips of the images a screen shows. A group with fewer than two images left, or two not excluded, is no finding. Before the first embed the answer says `ready: false`. A leak is only a finding: moving an image between roles or excluding it is always the person's explicit action.
- **Label check** (`ml/curation/label_check.py`, `label_report.py`; classification and anomaly): `GET /projects/{id}/curation/label-check?type=` lists the images a person labelled whose class disagrees with a confident prediction. Each labelled image gets two guesses made without it, averaged: a vote of its 5 most similar labelled images (cosine on the stored embeddings) leaving out its own near-duplicate group, and a ridge head fitted by group k-fold. The confident-learning cut follows: a class's threshold is its mean probability on the images labelled with it, and an image is a possible mislabel when another class passes its own threshold and leads the given one by at least 0.25 (`MIN_LEAD`: a smaller lead is a doubt between classes that look alike, not a wrong label); the answer is sorted by the lead (`score`) and gives the probabilities of both classes (`shares`) and the nearest labelled `neighbours`, which the row of Curation turns into its reason. It needs at least two classes with three groups each, else `ready: false, reason: not_enough` (`not_embedded` before the first embed). The images kept to measure stay blind: they are not checked and are never neighbours; excluded images are left out. The work is matrix products over the labelled images only, a block of rows at a time keeping the 5 nearest of each, so its memory grows with the labelled images and not with their square, but its time grows with their square. So the result is stored in `curation/label_check.<type>.json` (`label_check_store.py`) with a signature of its inputs (the stamp of the groups file and the class of every checked image) and read again while they match. When they no longer match, a type with up to 5000 checked images is checked again within the request; a larger one answers with the stored check marked `stale: true` and queues the `curation_label_check` light job (`label_check_job.py`, cancellable, `job` gives its id), and before the first check answers `reason: checking`; Curation follows the job and reads the check again when it ends. The suspects of the scope are counted (`count`) and come a page at a time (`offset`, `limit` up to 500); `GET .../label-check/flags?type=&ids=` gives the suggested class of the suspects among given images, for the chips of the grid. Other types answer `supported: false`.
- **Diverse picks** (`ml/curation/picks.py`, `picks_report.py`): `GET /projects/{id}/curation/picks?count=&task=&type=` picks images to label next by farthest-first on the stored embeddings, with no model: the candidates are the active images nobody labelled and not kept to measure (of one task when `task` is given; the distance is still measured from the taught images of the whole project), the first pick is the furthest from the taught set (from the centre of all candidates when nothing is taught), each next one is the furthest from the taught images and the earlier picks, and the first round takes at most one image per near-duplicate group. Answers `ready: false` with `not_embedded` or `nothing_to_pick`.
- **Exclusions in groups and in the learn order**: the embed job groups only the active images, and `GET .../ml/groups` and the embeddings summary leave the excluded ones out of every group count (`Groups.without`), so a group made stale by a later exclusion is already right when read. The learn order and the suggestions are built from the label list, which never gives an excluded image.
- **Image health** (`ml/curation/health.py`, `health_job.py`, `health_report.py`): `POST /projects/{id}/curation/health` queues the `curation_health` job (202, scan lane, beside the light lane so an import never waits for it; follows one already active), which decodes each image once (Pillow and NumPy, no model) and writes `<project>/curation/health.json` by image id: `readable`, `intact` (the bytes still hash to the image id, so a changed file is told apart), `width`, `height`, `aspect`, and, on a copy of at most 512 px on the long side, `brightness`, `contrast` and `sharpness` (variance of the Laplacian). A rerun measures only the images with no entry and keeps its progress when cancelled. The file is kept in memory while its stamp is unchanged. `GET .../curation/health` reads them at thresholds the caller moves (`min_side` 64, `max_aspect` 4, `min_contrast` 0.02, `dark` 0.08, `bright` 0.92, `min_sharpness` 25 by default) and gives the `counts` of `unreadable`, `missing` (the file is looked up on disk at read time: each folder of the store is listed, and the listing is kept while the folder's modification time is unchanged and older than two seconds), `changed`, `tiny`, `odd_shape`, `uniform`, `dark`, `bright` and `blurry`, the image count of each tile of the Curation screen (`unusable`, `odd`, `exposure`, `blurry`) in the `task` asked. `GET .../curation/health/flags?ids=` (at most 500 ids, the same thresholds) gives the tiles that flag each of those images in any task, the chips of the images a screen shows. With `tile`, `offset` and `limit` (100 by default, at most 500) it also gives one page of that tile's `rows` (each image once, under its first issue, with its measures and `image_state`) and `rows_total`; the screen reads the next page as the list scrolls. Nothing is excluded automatically.
- **Similarity map** (`ml/curation/projection.py`, `clusters.py`, `map_store.py`, `map_job.py`, `map_report.py`, worker `ml/workers/curation_umap.py`): `POST /projects/{id}/curation/map` queues the `curation_map` job (202, light lane; at least 20 embedded images). It reduces the stored embeddings of the active images with a deterministic NumPy PCA to 50 dimensions, clusters them (k-means on the PCA vectors, k from 4 to 30 by silhouette on a sample, the biggest cluster is 0), and runs UMAP (cosine, `n_neighbors` 15, `min_dist` 0.1, fixed seed) in the ML Python through the worker protocol. When `umap-learn` is not installed there, or the worker fails, the PCA layout is stored and the map says `pca` with the reason (`fallback`). The result is `<project>/curation/map-<extractor_fp>.npz` with a key that hashes the extractor and the embedded images. `GET .../curation/map?task=&type=` gives the points in columns (`ids`, `x`, `y`, `cluster`, `role`, `label`, `task`, `group`) and the `clusters` (size and dominant class): the stored map when its key matches (`fresh: true`), else the instant PCA layout of the same embeddings (`fresh: false`, clusters kept in memory per set of images). The scope (all images, or one task) is a filter over the same coordinates, never another projection. A taught image gives its class; an image kept to measure never does. The map answer carries `umap: {installed, installable}` from the device probe; `POST /ml/install-extra` (`extra`, `consent`) queues the same `ml_install_extra` job as `/ml/install` for an extra no family names (`STANDALONE_EXTRAS` in `ml/catalog/extras.py`, today `umap`), with the same consent, busy refusal and probe afterwards, and the PCA layout stays as the fallback. The `umap` extra (`umap-learn>=0.5`) is in the extras table and `pyproject.toml`; its licences (checked on PyPI): umap-learn BSD, pynndescent BSD-2-Clause, numba BSD and llvmlite BSD-2-Clause, scikit-learn and scipy BSD-3-Clause.
- **Curation selection** (`ml/curation/selection.py`, `review_queue.py`, `roles.py`; `web/api/curation/curation_selection_api.py`): `POST /projects/{id}/curation/selection` takes `ids` or a `cluster` of the map (exactly one, else 422), an optional `task` scope and a page, and answers a page of images in the shape of the Images list, every selected `ids` and a `summary` (`taught`, `measure`, `unlabeled`, `classes`, images per task); excluded and trashed images are not selectable and a kept-to-measure image never gives its class. `POST .../curation/review` sends the images that wait for an answer to a suggestion to the review queue (`<project>/curation/review.json`; the others come back in `skipped`), `GET` gives the part still pending (the Label screen opens it with the `ids` filter), `DELETE` empties it. `POST .../curation/role` (`ids`, `role` `teach` or `measure`, `confirm`) says what a switch would change (`changes`, `leaving_measure`, the `versions` made before) and, with `confirm: true`, keeps the images to measure or teaches with them through the existing reserve and promote, never by itself.
- **Image search by text** (`ml/search/`; `web/api/curation/curation_search_api.py`; worker `ml/workers/text_tower.py`, no language model): the image embeddings of SigLIP 2, Perception Encoder Core and TIPS share a space with the text of the same network. `ml/search/text_towers.json` pins, for every variant of those components, the checkpoint of its text tower and its tokenizer file (OpenCLIP checkpoints of `timm/ViT-B-16-SigLIP2` and `timm/PE-Core-*`; the `*_text.npz` files and the SentencePiece model of TIPS); they are downloaded like any weights, only with consent, into the weights cache. `GET /projects/{id}/search/text/options` lists the three backbones with the images each has embedded and what a first search would download (`default`: the one with the most embedded images). `GET /projects/{id}/search/text?query=` ranks the active images by the cosine between their stored embedding and the vector of the text, best first (`results`, at most `limit`), or says why it cannot yet (`no_images`, `not_embedded`, `text_not_encoded`). `POST` does the same and otherwise queues the `text_search` job on the lane of the device: the missing image embeddings are computed by the embed job's own code (`run_embed`, the same cache and fingerprint), the text is encoded once and kept in `<workspace>/cache/text/<component>-<variant>-<sha8>/` (lower case, single spaces). The image vectors of Perception Encoder are stored before the last projection of its image tower; the worker returns that projection (no bias) and the ranking applies it to the stored vectors, which gives the joint vector exactly. TIPS is tokenized by `ml/workers/_spm.py`, a small reader of its SentencePiece BPE model, so no `sentencepiece` package is needed.
- **Regions of the map** (`ml/curation/regions.py`, `web/api/curation/curation_regions_api.py`): a region is a named, saved selection that keeps the image ids it held, its outline (`box`: two corners, `lasso`: a simplified polygon, `hull`: made from its images), a `#rrggbb` colour, its task scope and the name of the layout it was drawn on (`layout`, `<key>:<method>`, given by the map answer and by `map_store.current_layout`), in `<project>/curation/regions.json`. The ids are the truth: a new layout never changes them, and `GET /projects/{id}/curation/regions` says for each region whether it was drawn on the layout of now (`fresh`), how many of its images are active (`count`) and leaves out the images deleted for good. `POST` saves one from `ids` or a `cluster` (with the outline drawn in the browser, or none for a hull to make later), `PATCH` renames, recolours or reshapes it (a new shape comes with the images it holds now and the layout), `DELETE` removes only the region and returns it, and `POST .../regions/restore` puts it back with its id. Regions may overlap. The selection route takes `regions` (a list of region ids) beside `ids` and `cluster` and answers the union of their images. 404 `region_not_found`. `PUT .../regions/selection` keeps the selection that Open in Images sends when it is too long for the address, in place of the one before; the list leaves it out of `regions` and gives it as `selection`, and `GET .../images?region=selection` lists it.
- **Not-comparable flag**: a version records the excluded images it was made with (`exclusions` in its card when there were some, and in `measure.json` when measured again), and its learning fingerprint (`support.fingerprint`) now includes them (unchanged when none). `read_card` adds `measure_not_comparable` when the excluded set changed since (`exclusions`) or when images of its type changed role after the measure was made and the images kept to measure differ from the ones it graded (`roles`: `curation/roles.json` keeps, per annotation type, the time of the last reserve or promote and the images kept to measure after it; the version compares them with `check.json`, or with `check` of `measure.json` when measured again, so a change in another type or one that was undone flags nothing; a version without its set, or a project whose file has only the project-wide time of an older version, falls back on the time). Information only: nothing blocks a comparison, and measuring again takes the set of that moment as its basis. The learning curve of Evaluate joins only the versions of a family measured on the same reference images (the same `n`, the same `similar_to_example`, no flag) and names the others under the chart; its table says what each version was measured on.
- **Embedding skips excluded images**: the embed job, its missing count and the learning that chains an embed read the active images, so an excluded image is not embedded (a vector it already has stays in the cache and is dropped from every map and group).
- **Overview link**: the Overview reads `GET .../curation/findings` once and, when `counts.leaks` is above 0, shows one line with the number and a link that opens the Curation tab of Data (`components/curation/curation-link.js`); it never writes anything.
- **Busy**: `project_busy` is answered while an import or export marks the project **or a job of the queue is
  queued or running with that project** (`Projects.add_busy_source`, wired to `Scheduler.busy_reasons`, reason
  the job kind, once, put in words by `ui.reason.<kind>`). The same check refuses to delete the project, a class or an annotation type.
- **Impact**: `GET .../tasks/{tid}/impact?job=` and `GET .../impact` count what a delete would take: `images`, and,
  over every annotation type, `labels` (a class or objects), `references` and `suggestions`, read from the label
  index (no label file is opened).
- **Compatibility, no migration**: a project without `tasks.json` that has images gets `Task 1` with every image
  in the order of `images.json` the first time its tasks are read (the file is then written; no released file is
  touched). Images found in no task later (added by code that does not know about tasks) go to a new task in the
  same way, except while a job uses the project. Tests read the workspace written by the released code
  (`fixtures/released_format_1`) and check that it reads as `Task 1` with nothing lost.

`tasks.json`:

```json
{"format_version": 1, "next_id": 3, "tasks": [
  {"id": 1, "name": "Task 1", "created": "2026-11-29T12:00:00+00:00", "job_size": 20, "open": false,
   "incomplete": false, "touched": "", "images": ["a1b2c3d4e5f60718", "..."]}]}
```

The tasks of a project are kept in memory until the file changes (stamp of size and time), with the set of ids
they hold, so listing 50,000 images costs one pass. Changes run under the lock of the project. Export can be
limited to one task and its `manifest.json` records the tasks of the exported images (`id`, `name`, `job_size`
and the number of exported images of each).
An exported image whose EXIF orientation turns or mirrors it is written upright, in the same format and without
the tag (`data/export/upright.py`), so its pixels match the boxes and shapes, which are in the orientation shown;
every other image is copied byte for byte.

```
<workspace>/
  workspace.json              {format_version, created, counters: {project: n}}
  workspace.lock              {pid, host, started, port?}
  trash/<id>-<time>/          deleted projects, restored or deleted for good from the Trash page
  settings.json               {language, theme, hotkeys, ml_python, limits, weights_cache, disk_budget_gb}
  queue.json                  {format_version, jobs}: waiting, running and the last 200 finished jobs
  store/<id[:2]>/<image_id>.<ext>   original images, content-addressed, one copy per workspace
  store/masks/<id[:2]>/<mask_id>.<ext>   segmentation masks found next to images, same idea (never listed as images)
  tmp/upload-*/               browser uploads until their import job is queued (then in runs/<job id>/uploads)
  cache/
    thumbs/<id[:2]>/<image_id>.webp   256 px long side, EXIF-upright, rebuildable
    weights/<component>-<variant>-<sha256[:8]>.<ext>   pinned weights, downloaded only with consent (3.3.1)
    embeddings/<extractor_fp>/
      extractor.json          what the fingerprint stands for (component, variant, weights sha256, preprocessing)
      s<time><random>.npy     float32 (n, d), L2-normalised rows
      s<time><random>.json    the commit of the segment: {format_version, ids, dim}
    patches/<extractor_fp>/<id>.npy      fp16, opt-in (anomaly, dense)
    sam/<id>.npy              SAM encoder embedding, on demand
  projects/<id>/
    project.json              {id, name, description, types, created, updated, classes[{id,name,color,type?,key,source_number?}], next_class, source_names?, seed,
                               extractor}
    groups.json               near-duplicate groups (3.5): {format_version, extractor_fp, threshold, at,
                               groups: {image_id: group_id}}
    images.json               {format_version, images: {image_id: {name, aliases[], ext, source, bytes, w, h,
                               added, group, masks?: [{id, ext, source}]}}}; insertion order = import order
    tasks.json                {format_version, next_id, tasks: [{id, name, created, job_size, open, incomplete,
                               touched, images[]}]}; see 3.0.1 (absent in a project made before tasks)
    labels/<image_id>.json    see 3.2; no file = never labelled (rev 0)
    labels.index.json         disposable cache of the in-memory label index of classification (see 3.2)
    labels.<type>.index.json  the same for another annotation type
    labels.<type>.pace.index.json  disposable cache of the recent times a person labeled (pace)
    masks/<image_id>/<object_id>.png     1-bit brush masks
    snapshots/s<N>.json       frozen sets (role check or train)
    models/
      current.json            {classification: {n, history[]}, ...}
      m<N>/model.json         immutable card
      m<N>/reserved.json      {format_version, job}: the number is held by a learning that has not written its card
                              yet; removed with the card (4.1)
      m<N>/head.npz           prototypes / W, b; no pickle
      m<N>/support.json       {image_id: class_id}
      m<N>/order.json         the most useful order of the images it answered for (see 3.6)
      m<N>/reference_scores.json  anomaly: the score of each image kept to measure (Compare)
      m<N>/measure.json       the newest measure of a version of boxes, polygons or masks (Measure again, 4.1); the
                              card keeps its own
      m<N>/eval.json          metrics per check snapshot
      m<N>/verdict.json       verdict against the `current` of the time
      m<N>/weights/           only fine-tuned families
    suggestions/m<N>.jsonl    cached dense suggestions
    exports/                  generated ZIPs and ONNX
  runs/<job_id>/              run folder of a worker job: spec.json, worker.log, cancel, out/; removed when the
                              job ends (done, failed or cancelled), kept only while the job waits to resume
                              (5.1); at start every folder no resuming job owns is removed (short path on
                              purpose); Settings lists it with the caches (`runs`)
    out/checkpoint/last.pt    a fine-tuning: its state at the end of its last epoch (5.1); removed once its
                              weights are written
  bench.json                  results of `continuous-learning bench` by <component or family>:<variant>:<device> (9.1)
```

Numbers (project, snapshot, round, model) are never reused. `cache/` is **always disposable**: deleting it loses
no user data, only recompute time.

```mermaid
flowchart TB
  IMG["Image<br/>images.json"] --> LAB["Labels<br/>labels/id.json"]
  IMG --> EMB["Embedding<br/>content-hash cache"]
  LAB --> SUP["Support set<br/>derived"]
  EMB --> SUP
  SUP --> SNP["Snapshot<br/>train or check"]
  SNP --> MOD["Model m N<br/>immutable"]
  MOD --> VER["Verdict<br/>vs current"]
  MOD --> SUG["Suggestions<br/>model"]
  SUG --> LAB
  MOD --> RND["Round<br/>active learning"]
  RND --> IMG
```

### 3.1 Image identity

`image_id = sha256(bytes)[:16]`. Same bytes under different names = one id with aliases. Same pixels with
different bytes (recompression) is another image: exact dedupe only; near-duplicates are handled by groups
(3.5). Windows is case-insensitive and Unicode normalisation differs (NFC/NFD): names are stored as given and
files are addressed by id, so there is no collision.

Ingestion (`data/media/images.py`, `data/media/thumbnails.py`) in the order it runs for each file:

1. Only `jpg jpeg png bmp tif tiff webp` (any case) are imported. Walking a folder skips other files (they
   are counted as `ignored`), hidden folders and macOS `._` files; a file given by name with another
   extension is refused as `unsupported_type`.
2. The id is hashed in 1 MiB chunks. If the project already has the id the file is a **duplicate**: its name
   becomes an alias when it is new, nothing else changes (same names again change nothing).
3. A new original is copied into a temporary file of the store while the bytes are hashed again (a file
   that changed in between is refused), decoded to make the thumbnail (this is what finds a truncated
   or corrupted file) and only then moved to `store/`. The store never holds an unchecked file. The
   extension in the store is the **real** format read from the bytes, so a PNG named `.jpg` is served as
   `image/png`. When another project already stored the bytes, only the header is read.
4. The project index is written every 32 new images (5% of the index when it is big) and always before the
   import returns, also on cancel or on a full disk, and an image enters the index only after its original
   and thumbnail exist, so a stop at any moment leaves a consistent index; at worst an original stays in
   the store without being listed.

Refusals carry a code in the report (`empty_file`, `unsupported_type`, `not_an_image`, `corrupted_image`,
`truncated_image`, `image_too_large`, `unreadable_file`; text `error.<code>`). Dimensions are those a person
sees (the EXIF orientation is applied). The decompression-bomb guard is set explicitly:
`Image.MAX_IMAGE_PIXELS` = 256 MP, a picture above it is refused as `image_too_large`; below it any size is
accepted and the thumbnail is made with JPEG `draft` (decoding at reduced scale) or `reduce` (integer box
shrink) before the resize. The `group` of an image is the folder it came from (a browser upload gets
`upload-<time>`); near-duplicate grouping (3.5) works inside groups.

**Segmentation masks next to images** (`data/media/masks.py`, `detect_masks`, on by default). Datasets such as Magnetic Tile
Defect keep the mask of `expX.jpg` in `expX.png` in the same folder; imported as images they would fill the grid, and
the black ones would be duplicates of each other. The import therefore pairs, conservatively, in two steps:

1. By name (`find_pairs`, pure, one decision per candidate): a `.png`, `.tif`, `.tiff` or `.bmp` file is a candidate mask of
   the image that has, with exactly one match and in this order, (a) the same base name in the same folder and another
   extension that is not a mask extension (`a.jpg`, `a.png`), (b) the base name without a `_mask`, `-mask`, `_gt`,
   `-gt`, `_label`, `-label`, `_segmentation` or `-segmentation` ending (`a.jpg`, `a_mask.png`, `Part0.jpg`, `Part0_label.bmp`; the image may be a PNG), (c) the same relative name in a parallel folder: the
   mask in a folder called `masks` or `mask`, the image at the same place in `images`, `imgs`, `image` or `img`; (d) a parallel tree: the mask in a folder
   called `ground_truth`, the image at the same place without it, with the base name of the mask as it is or
   without its ending (`ground_truth/scratch/000_mask.png`, `scratch/000.png`: the layout of MVTec AD).
   Names are compared ignoring case; several possible images make the mask ambiguous (not paired); a file matched as
   the mask of an image is never the image of another. An upload pairs only files of the same request, by the relative path the browser sent in the `paths` form field
   (one per file, same order; folders without `..`; the bare name when absent). The browser therefore groups a photo
   and its masks with the same rules (`upload-units.js`) and never splits them between batches.
2. By content (`read_mask`), after the image is stored and its displayed size is known: the file must really be a
   PNG, TIFF or BMP (any extension is checked against the format; a BMP is stored as a PNG with the same pixels), have exactly the image's width and height, and either at
   most 8 distinct values (binary, palette, 0/255 in RGB, a few class numbers; one value, a black mask, is fine) or
   up to 256 values of which the two most frequent hold at least 95% of the pixels (a binary mask whose edges were
   smoothed by a resize, as in the real dataset). Photographs have far more values and no dominant pair.

A mask that passes is copied (hash of its bytes, temporary file, `fsync`, rename) into `store/masks/` and added to the
`masks` of the image it belongs to (`id`, real extension, `source`); an image without masks has no `masks` key, so
old indexes read unchanged. Equal masks (many black ones) are one stored file, and re-importing the same folder keeps
them without touching the index. A mask is attached to the existing image when its photo was a duplicate. When unsure
(size mismatch, too many values, an ambiguous or refused photo, an unreadable file, a copy that failed) the file is
imported as an ordinary image, so nothing is lost, and counted in `masks_unsure`. The job result `counts` carry
`masks` (recognised and kept, those already kept included) and `masks_unsure`; `total` still counts images only.
Masks are not in the grid or in the image list; the segmentation type reads them from `masks` and
turns them into `objects` of the labels.

**Removing images** edits only the project index (and takes the images out of their task, 3.0.1; a task left empty goes too). The original stays in `store/` (another project may use
the same bytes) and is not served any more, because the file routes answer only for ids that some project
lists. No reference counting is kept: freeing originals that no project index lists (also looking at the
indexes inside `trash/`) belongs to `gc` of the disk budget. Removal and project deletion are
refused with `project_busy` while an import or another job uses the project (the params are the project `name`
in `project`, its `project_id` and the `reason`, which the texts put in words: `ui.reason.import`), and only one
import per project is accepted at a time: while one is queued or running a second one (a folder, an upload or an
import with classes) is refused with `import_in_progress` (409) before anything is copied or created (the check and
the queueing are one step under a lock, `jobs.submit_import`). Error texts never show internal ids (`p0019`, `c004`)
or tokens: they name the project or say that the thing "may have been deleted".

### 3.2 Labels and provenance

One JSON file per image keeps autosave small and atomic and lets several tabs work without rewriting a large file.

```json
{
  "format_version": 1, "image_id": "a1b2c3d4e5f60718", "rev": 7, "state": "labeled",
  "image_classes": [{"class": "c002", "source": "human", "at": "2026-12-01T10:00:00+00:00", "via": "batch"}],
  "objects": [
    {"id": "o1", "kind": "box", "class": "c003", "bbox": [0.12, 0.30, 0.25, 0.18], "source": "human"},
    {"id": "o2", "kind": "mask", "class": "c005", "png": "masks/a1b2c3d4e5f60718/o2.png",
     "source": "confirmed", "from": {"model": 4, "round": 2, "score": 0.81}}
  ],
  "suggestions": [
    {"id": "s1", "kind": "class", "class": "c003", "score": 0.64, "model": 4, "run": "r2"},
    {"id": "s2", "kind": "box", "class": "c003", "bbox": [0.5, 0.5, 0.1, 0.1], "score": 0.64, "model": 4, "run": "r2"}
  ],
  "rejected_suggestions": [{"class": "c003", "model": 4}],
  "updated": {"by": "human", "at": "2026-12-01T10:00:00+00:00"}
}
```

| `source` | Meaning | Part of the support? |
|---|---|---|
| `human` | Created by a person (batch labelling in the grid also lands here with `via: batch`) | Yes |
| `corrected` | A suggestion the person edited (`from` is kept) | Yes |
| `confirmed` | A suggestion accepted one by one | Yes (it was reviewed) |
| `accepted_batch` | Accepted in bulk with "Accept as they are" | **No**, unless the user opts in per project |
| `model` | A suggestion (lives only in `suggestions`) | No |
| `rejected` | Suggestion refused (lives in `rejected_suggestions`) | No: only lowers its ranking, never a negative example |

- Coordinates are relative (0 to 1); classes use **stable ids** (`c001`, as in `project.json`, not numbers), so
  renaming never breaks a fingerprint or rewrites a label.
- **Extensible shape** (implemented for the image class; the rest is the same record): `image_classes` is the
  class of the whole image, `objects` holds boxes, polygons and masks (`kind`, `class`, `source`, geometry or
  `png`) and every operation keeps `objects`, `suggestions` and `rejected_suggestions` as it found them, so
  the other annotation types add items without a migration. `suggestions` items are typed by `kind`: `class`
  for the class of an image and `box` for a box of a detection type (`labeling/boxes/review.py`).
- **One block per annotation type** (3.0). The keys above (`rev`, `state`, `image_classes`, `objects`,
  `suggestions`, `rejected_suggestions`, `updated`) are the label of one type. The root of the file is the block
  of `classification` (the shape of format 1); another type has the same block under `types.<type>`
  (`{"types": {"detection": {"rev": 2, "state": "labeled", "objects": [...], ...}}}`), and the file is
  then format 2. `rev`, conflicts (409 with the current label of that type in `params.current`, which names
  its `type`), provenance and `label_protected` are per type, so editing boxes never makes a class edit fail.
  Only a type whose label is the class of the whole image (`classification`) takes a class (set, bulk, import,
  suggestion); another gives `type_not_available`. Likewise only a type whose label is a set of boxes
  (`detection`) takes boxes.
- **Boxes** (`detection`, `labeling/boxes/boxes.py`). A box is an item of `objects`:
  `{"id": "o1", "kind": "box", "class": "c003", "bbox": [x, y, w, h], "source": "human", "at": "..."}`, with
  `bbox` relative to the image (origin top left) and the class as its stable id. The client saves the whole
  list of boxes of one image at a time (`PUT .../labels/{iid}/boxes` with the `rev` of the detection block), so
  undo and redo are a new save of an earlier list. The server clamps each box to the image and rounds it to
  1e-6; a box with a side of zero or under one pixel of the image is `box_degenerate`, a box with nothing
  inside the image `box_outside`, and anything that is not four finite numbers, or an id sent twice,
  `box_invalid` (all 422, with the position of the box in `params.index`). A box keeps its id, provenance,
  time and `from` while it does not change; an edit by a person keeps `human` (and `corrected`) and turns
  `confirmed` or `accepted_batch` into `corrected`; a new box takes the provenance sent (`human` by default,
  one of the four label provenances). Objects of another kind are kept as they are.
  A box (and a polygon) may carry the flags `occluded`, `truncated` and `difficult` (`"occluded": true`); a flag
  that is off is not stored, an old label reads as all off and no file is migrated. `BoxIn` and `ShapeIn` take
  the three as optional booleans: a client that sends none keeps the stored flags. Changing only a flag keeps the
  provenance and the time. The flags are not part of the dataset view of a family, so they never change learning.
- **Polygons and masks** (`segmentation`, `labeling/shapes/shapes.py`). An object is
  a polygon (`{"kind": "polygon", "points": [[x, y], ...], "holes": [...]}`, relative vertices rounded to 1e-6)
  or a mask (`{"kind": "mask", "png": "masks/<iid>/<object id>-<hash>.png", "bbox", "area"}`), with the class
  id and provenance. The client saves every object of the image at a time (`PUT .../labels/{iid}/shapes` with
  the `rev` of the type block); a mask arrives as a PNG (base64) or a COCO run-length and is stored as a 1-bit
  PNG of the image size, one file per object, written atomically before the label JSON under a name that
  changes with the content (`labeling/shapes/mask_files.py`); after each write the files no block of the image points
  to are removed, and discarding the image removes its folder. A mask object sent with its id and no pixels
  keeps its file. Errors: `shape_invalid` (wrong fields for the kind, an id sent twice), `shape_degenerate`
  (fewer than three vertices left after clamping to the image, under one pixel of area and filling no pixel, so a ring that crosses itself is kept when the even-odd rule fills it, or a mask with no pixel), `mask_invalid` (a PNG or run-length that does not
  decode to the image size), 413 `mask_too_large`, `absent_has_shapes`. Provenance, `complete` and `absent`
  follow the boxes. `POST .../shapes/{oid}/convert` turns a polygon into a mask or a mask into polygons with a
  tolerance in pixels (one polygon per part, the largest keeps the id); the regions of a class are
  the union of its objects (the later object wins an overlap). The summary counts objects per class in
  `boxes_per_class` and the status of the image as for boxes.
- **Negatives of boxes** (family contract, [models/README.md 2.4](models/README.md#24-data-each-family-can-use)).
  The detection block also holds `complete` (every object of every class is drawn: the rest of the image is
  background) and `absent` (class ids marked "not here", which may not have a box on the image:
  `absent_has_boxes`). Both are written only when set and change `rev` like a box. Without them a missing box
  is unknown, never a negative. An image is labelled in detection when it has a box, `complete` or an absent
  class; the summary counts the images with boxes of each class (`per_class`), the boxes of each class
  (`boxes_per_class`) and the images marked complete (`complete`).
- **Reference labels** (role, not provenance). A label that came with an imported dataset can be kept *to
  measure* instead of to teach. It lives in an optional `reference` block of the type, next to `image_classes`:
  `{"class": "c002", "source": "import", "at": "...", "via": "measure_some", "seen_at": "..."}`. `via` is the
  choice of the import that kept it (`measure_some`: the rest after teaching from a few; `measure_all`);
  `seen_at` appears when a person labels the image. The support never reads the block (`derive_support` looks
  at `image_classes` only; a rule test keeps it so), the image stays `unlabeled` for the person (it appears in
  "to label", in suggestions and in review), and writing or removing a reference does not change `rev`. A file
  with a reference is format 2 (an older version refuses it instead of dropping the block); a file without one
  is byte for byte what the released versions write. An image has one **role** in the evaluation:
  `support` (it has a class), `reference` (it has a reference that no person has seen) or `unlabeled`. When a
  person labels an image that has a reference, `seen_at` is set: the image leaves the evaluation for good (even
  if the label is cleared later) and the pair (the person's class, the reference's) feeds the agreement
  statistic. A class set with the dataset's own label (`via: import`) moves the reference into the label (the
  reference is dropped); "use as examples" (`POST .../labels/promote`) does the same on request and never
  replaces a label a person made; "keep to measure" (`POST .../labels/reserve`) is the reverse, for a person who
  labels by hand: the class (or the boxes and `complete`) of the selected images, or of a share drawn at random
  inside each class (`labeling/classes/reserve.py`), moves into a reference with `via: measure_hand`; for boxes promotion moves the reference boxes (ids renumbered, `source: human`,
  `via: import`) and `complete` into the label and drops the block, so the dataset view reads them and the
  reference never measures them again. `Labels.import_references` writes a reference and gives no reference to an
  image already taught by an import with the same class, so a re-import with a different choice never makes an
  image both. The reference of a type of boxes has no `class`: it holds the boxes of the dataset in `objects`
  (`{id: "r1", kind: "box", class, bbox}`, no provenance) and `complete` when the dataset says every object is
  drawn. The Label screen never shows it, the dataset view of the boxes (`box_dataset`) and the counts never read
  it (a rule test keeps it so), and a person who saves the boxes of the image sets `seen_at`.
  `Labels.import_box_reference_batch` writes it (and gives none to an image already taught the same boxes by an
  import); `Labels.import_box_batch` sets the boxes of an import as examples (`human`, `via: import`), keeps or
  replaces a different label and moves a reference into the label, as `import_classes` does for a class.
  The reference of a type of polygons and masks works the same way with its objects (`polygon` or `mask`,
  without provenance; a mask keeps its own file under `masks/<iid>/`, which the clean-up after each write
  keeps): `Labels.import_shape_batch` and `Labels.import_shape_reference_batch` write an import as examples or as a
  reference, "keep to measure" moves the polygons, masks and `complete` of a label into it and "use as
  examples" moves them back with `source: human` and `via: import`. The mask file of a reference is never
  served by `GET .../masks/{oid}.png`, which reads the label only.
- **Paired masks into labels** (`data/importing/segmentation/mask_import.py`). The mask files an import paired with the
  images (`images.json` `masks`) label nothing by themselves. `GET .../types/{type}/paired-masks` lists their
  pixel values (palette index, grey level, or `r<<16 | g<<8 | b` in colour) with the number of images that
  have each; `POST` the same path with the class of each value (`values: [{value, class_id}]`, the other
  values are background) and the choice of an import (`purpose`, `per_class`, `seed`, `conflicts`) queues an
  `import_images` job (`params.source: masks`). The Data page asks this after an upload or a folder import
  that kept masks (`components/data/data-masks.js`): each value with its colour and image count, its class (the
  background, an existing class of the segmentation type or a new one, created first; 0 starts as background)
  and what the labels are for. Each connected part of a value (pixels joined by a side) is
  one object of its class. Every image
  with a mask file is complete, so one without a mapped value is No object. The images drawn to teach
  (`reference_split`, stratified by the class with the most pixels) get examples, the others a reference;
  the result counts `set`, `replaced`, `kept`, `same`, `taught`, `reference`, `objects`, `reference_objects`
  and `unreadable` (a file that cannot be read or is not of the size of its image).
- `rev` counts changes to the labels (`image_classes`, `objects`). A **suggestion write does not bump `rev`**, so
  a model job never makes a person's edit fail with 409. A cleared label keeps its file and its `rev` (the
  `rev` of a file is never reused); an image that never had a change has no file and reads as `rev` 0.
- `updated = {by, at, via?}` is the light history: the provenance (`by`), the time of the last change and how it
  was made when known (`click` or `key` sent by the Label screen with `PUT`/`DELETE`, `accept`, `correct`,
  `reject` and `undo` of a review, `batch`, `import`); `via: batch` on an item marks a selection labelled in the
  grid. A bulk write has no `rev` check (the person picked the
  class for the whole selection), each image is its own write and the report lists the ones that failed. The
  Data grid clears its selection after a selection label, so an image never rides along into the next one.
- `history` (written once a class is replaced or cleared) keeps the classes the image had before, oldest first,
  each with `replaced_at`, `replaced_by` (the provenance of the change) and `replaced_via` (how, as in `updated`),
  so a changed label can always be traced; the label API returns it and the Info tab of Label shows it. It keeps the last 50 items.
- Only `human`, `corrected`, `confirmed` and `accepted_batch` can be stored in `image_classes`/`objects`
  (`invalid_provenance` otherwise: `model` and `rejected` live only in the suggestion lists). A bulk
  acceptance (`accepted_batch`) over a label a person made or reviewed is refused (`label_protected`).
- **Label index** (`labeling/classes/label_index.py`): counts, filters and the support never read the label files. Each
  annotation type of a project has an in-memory index (revision, class, provenance, number of objects, boxes
  per class, `complete`, absent classes and reference per image, with the classes of the objects of a reference
  of boxes, polygons or masks, which the summary counts per class) built on first use and updated by every write (a write updates every loaded index of the project,
  since the file stamp changed); it is saved to `labels.index.json` for classification and
  `labels.<type>.index.json` for another type (one row per file with its `(mtime, size)` stamp; a seventh cell,
  the number of objects, only when there are objects or a reference, then the class of the reference and `1`
  when a person has seen the image, the suggested class and level and, for boxes, the boxes per class
  (`c001:2;c003:1`), `1` for complete and the absent classes, then the rejected classes, for a reference
  of objects its classes (`c001;c002`) and, for an image with objects, the boxes per class that are not examples
  (bulk-accepted and not chosen as examples), so the rows of classification without a reference are the
  released rows)
  after a scan, every
  500 writes and on shutdown, so a restart re-reads only files that changed (and the files whose row an earlier
  version saved without the classes of a reference of objects or without the boxes that are not examples). The
  learn state of a type of boxes or shapes (the Models page) counts its support from these rows. The cache is disposable (delete it
  and the next start scans). A file that cannot be read (damaged, or a newer `format_version`) is listed in
  `damaged` and counts as unlabelled; it never breaks a list.
- **Review of suggestions** (`labeling/classes/review.py`, from the label index): an image is *pending review* when it
  has no label in the type and a model suggestion. In any scope (project, task, job) each image is in exactly one
  bucket, so the counts add up: *to label* (no label, nothing to review), *to review* (no label, pending) and
  *labeled*. A suggestion never counts as a label, progress or support. An image whose reference no person has
  seen is *held back*: it is not pending, no list or `GET .../suggestions/{iid}` gives its suggestion, and it
  counts in *to label*, unless the request asks for it with `include_reference=true` (labelling it takes it out
  of the measure). The review order is Uncertain, Don't know, then Likely, import order inside a level.
- **Orphans**: removing images from a project removes their label files, every type (the image store tells
  `Labels.discard`);
  deleting a project moves its labels to the trash with it. A label whose image the project no longer lists
  (a crash between the two steps) is ignored by lists, counts and the support. Labels stay editable while a job
  runs; a project being deleted refuses them (404 once it is gone).
- `state`: `unlabeled | labeled | reviewed | skipped`. "Normal" (for anomaly) is a reserved class.
- Transitions: `model` -> accept one -> `confirmed`; accept in bulk -> `accepted_batch`; any edit of a
  `confirmed`, `accepted_batch` or `model` item -> `corrected`; `human` is never overwritten by a model write.
  A review write (`POST .../suggestions/{iid}/review`, one op `accept`, `correct` or `reject` per unit) copies
  the model, run, level and class of the stored suggestion into the label item as `from`, and records the
  answer in `updated.via`; `reject` moves the guess to `rejected_suggestions` (never a negative). `POST
  .../suggestions/{iid}/undo` takes the last review back (`via: undo`; a removed class goes to `history`), so
  the image is pending again; it cannot give back the `seen_at` of a reference.
- **Suggested boxes** (`labeling/boxes/review.py`; the checks of an answer, its write, its undo and the storing of
  the suggestions of a version are shared with masks in `labeling/review_store.py`). A detection version writes, for an image nobody labelled in the
  type, one suggestion per box: `{id: "s1", kind: "box", class, bbox, score, level, model, run}`, `bbox` relative,
  `level` `likely` or `uncertain` (a word, with the score beside it), ordered Uncertain first then by score, so the level
  the index keeps for the image is the least sure one (`Labels.suggest_boxes_many`; `rev` and the boxes never
  change, `rejected_suggestions` stay). Each box is one review unit of the same routes: `accept` adds it to the
  label as `confirmed` (`accepted_batch` with `batch`), `correct` with another class of the type as `corrected`,
  both with `from: {model, run, level, class, score, suggestion}` and removing the suggestion; `reject` moves it
  to `rejected_suggestions` (never a label). The next suggestions of the image leave out a box of the same class
  that overlaps a rejected one at IoU 0.5 (`without_rejected`) until a person forgets it: `POST
  .../suggestions/{image}/forget` with `class_id` marks the rejected boxes of that class `forgotten_at` (`restore`
  gives them back), and the label lists them in `rejected` with their `bbox`. `updated.suggestion` names the box answered, so `undo` removes the box it added and
  gives the suggestion back (or gives a rejected one back). Moving or resizing an accepted box is an edit of the
  label, which turns it into `corrected`. A box of a class marked absent is refused (`absent_has_boxes`), and an
  accepted box takes the image out of the evaluation like any label a person saves.
  A **check** is a suggested box with `check: true` that a version wrote on an image marked as having no object
  (complete with no box, or a class marked absent with no box) because the box contradicts the mark
  (`Labels.suggest_checks_many`, after a Learn). It replaces the previous checks of the image and leaves an image
  that has other suggestions alone; a version whose check a person rejected on the image does not flag it again.
  Accepting or correcting a check also takes the mark off (`complete`, or the absent mark of its class) in the
  same write and keeps it in `updated.unmarked`, so `undo` puts it back; rejecting it keeps the label. The image
  is pending review meanwhile, *to check* (`review.is_check`): `check=true` with `suggested=true` lists only those
  images and `suggestions.check` of the summary counts them (a part of `to_review`).
  An image stays pending review (counted in *To review*, listed with `suggested=true`, in no state and not in
  *Labeled*) while it has any suggested box nobody answered, whatever boxes it has already: a classification image
  leaves the review with its class, a box image leaves it with its last suggestion. One write may answer several
  boxes of an image (`ops` of the same action, up to 300, one `run` check for all, `updated.suggestions` for one
  undo): the screen uses it for Shift+A, the boxes of the image the slider shows (`batch`, so `accepted_batch`,
  never an example).
  `GET .../suggestions/summary` counts boxes and images per level for the scope (a task or a job) and gives the
  `thresholds` of the slider, score cutoffs placed by rank so each step adds a similar number of boxes, and
  `likely` (`{status, more_images, images_left}` of the calibration of the version that suggests, null without one: when Likely
  is not calibrated the screen says why instead of "No Likely boxes to accept", with the hint of
  `box_levels.missing_images` ("about N more images marked complete", an estimate that changes with each version)
  when it has a number; when N is more than `images_left` (the images still to label in the project) it says the
  images left probably are not enough), `likely_from` (the score from which that version calls a suggestion Likely,
  the mark on the slider; null while it calls none) and, with `above=`, `above` (`{boxes, images}` with a score of at
  least it, what "Accept all above" accepts);
  `GET .../suggestions/sample?level=&n=&seed=` draws a seeded simple random sample of the level, in random order, so a class that makes up most of the batch makes up most of the sample (`labeling/boxes/batch.py`).
  Neither reads a label of an image kept to measure.
  `GET .../suggestions/bound?checked=&wrong=` gives the `k` of "up to about 1 in k may still be wrong" after a person
  checked a sample (the exact one-sided 95% upper bound, Clopper-Pearson, of the share of wrong boxes: about the rule of three when none is wrong, valid for the batch because the sample is a simple random one; `k` is rounded down, never up, so the claim is not rarer than the bound); with `total`, the size of the batch, it bounds the suggestions accepted without a check instead (`unchecked` and `most`, the exact bound of a draw without replacement, hypergeometric; the checked ones are not at risk, so a sample that holds the whole batch gives `unchecked` 0 and the dialog says none is accepted unchecked), and
  `POST .../suggestions/accept-likely` queues the light job `box_accept_likely` that accepts every Likely box of the
  scope as `accepted_batch` (with `use_as_example` only on the explicit opt-in), leaving out the images of `leave_out`
  (those with a suggestion the person marked wrong in the sample, up to 300; they stay pending review); one image is
  one write, an image that cannot be written is skipped and listed with its reason (`labeling/boxes/accept.py`).
  With `min_score` (boxes, masks and regions; "Accept all above 0.25") the job accepts every suggestion with a score
  of at least it instead, Uncertain ones too, always as `accepted_batch`; it goes without a sample, so `checked`,
  `runs` and `use_as_example` are refused with it (422 `invalid_request`), as is a type of a class of the image.
  The sample gives the `run` of each suggestion and `runs`, the runs the suggestions of the level come from; the
  accept sends `runs` back (and the run of each suggestion of `checked`), so a newer version that replaced the
  suggestions after the sample was drawn is refused with 409 `sample_changed` before anything is queued, and an
  image replaced while the job runs is skipped with `sample_changed`. The four routes also serve the
  segmentation type for its masks and regions (`Labels.pending_mask_suggestions`): the sample comes as `masks`, the
  summary adds `provides_scores` of the version that suggests, the job is `mask_accept_likely`, and
  `use_as_example` is refused (see `docs/models/segmentation.md`).
- Concurrency: `PUT` and `DELETE` require the `rev` the client saw; mismatch = 409 `label_conflict` with the current
  label in `params.current`, so the UI can show it and reload the image.
- `label_hash` = SHA-256 (16 hex) of the canonical JSON of `image_classes + objects` without timestamps, `rev`,
  `via` and `rejected_suggestions`, coordinates rounded to 1e-6.
- Multi-label: an image labelled A without B is **not** a negative for B (open world). Negatives are explicit
  (`N` key: "no object of this class here") or the loss is masked per (image, class).

### 3.2.1 Labelled datasets: import with classes and export

A dataset can come with its classes outside the images. Two readers turn their source into a `Scan` (the files and the
class *name* found for each): `data/importing/classification/labeled_folder.py` (class folders, ImageFolder) and
`data/importing/classification/labeled_csv.py` (a CSV). The rest is shared
(`data/importing/classification/labeled_import.py`).

- **Folder level.** The class is the name of one folder above the image; the person picks which, counted from the
  chosen folder (`root`: 1 = the folder right under it) or from the image (`file`: 1 = its parent, 2 = the
  grandparent, never the chosen folder itself). `MT_Crack/Imgs/a.jpg` needs `file` level 2. The scan walks the folder
  once (hidden folders skipped, other file types only counted) and says, for every level that exists, how many
  names it gives and an example; `suggested` is the first of: right under the root, parent, grandparent, ... with
  two or more names. A file too near the root has no class name. A folder this app exported (`manifest.json`,
  `labels.csv` and `images/`) is recognised (`export` in the preview): with class folders the suggested level is
  `root` 2, the class folder under `images/` and `masks/`, so the masks are paired again; the `images` folder alone is
  recognised too (its masks are next to it, not in it: the dialog says to choose the export folder), and the flat
  layout, whose classes are in `labels.csv`, suggests a level with no names and points to the CSV.
- **CSV.** UTF-8 with or without BOM (anything else is `table_not_readable`, so a name is never garbled); the delimiter
  (`,` `;` tab) is detected from the header; the file and class columns are chosen (guessed from the usual names in English and Portuguese, ignoring case,
  accents, spaces and hyphens: `file`, `path`, `image`, `arquivo`, `nome_arquivo`, `caminho`... and `class_name`, `class`,
  `label`, `classe`, `rótulo`...; with none of them the first two columns are proposed and the preview says
  `guessed: false`, which the dialog shows as a note above the selectors; a column that is named but missing lists the
  columns the file has in `column_missing`, and a header with one column is `csv_too_few_columns`); paths are relative to the CSV or absolute; rows whose file does not
  exist are reported by name; an empty class cell has no class. A CSV import never looks for masks.
- **Preview** (`POST .../labeled-import/{folder|csv}/preview`, a dry run: nothing is copied or hashed). It lists each name
  with its images and masks (masks are paired by name and then checked by content, `masks.confirm_pairs`, the
  check the import makes, cached; a file named like a mask that is a picture counts as an image and in
  `masks_unsure`, so the counts of the preview are the ones of the result) and a *suggestion*: an existing class (matched ignoring
  case and accents), a new class, or `unlabeled` for the name `_unlabeled` (what an export calls images without a class) and for `Unlabeled`, `Unknown`, `no label` and the like, in any case, unless a class has that name.
  A prefix shared by every name (`MT_`) is only *offered*; the suggestions use it only when the request says
  `strip_prefix`.
- **Annotation type**: the preview and the apply take `type` (default `classification`), whose classes are matched
  and created and whose labels are set; a type the project does not have is `type_not_found` (404) and a type
  whose label is not the class of the whole image is `type_not_available`. The job `params` carry `type`.
- **Apply** (`POST .../labeled-import/{folder|csv}`): the body has one choice per name (`existing` + `class_id`, `new` +
  `new_name`, `ignore`, `unlabeled`; a name with no choice is ignored), `conflicts` (`keep` or `replace`) and
  `unclassified` (`skip` or `import` without a label the files with no class name). Every choice is validated before
  any class is created; the new classes are then created (an existing name is reused; a choice for a name that the
  scan did not find creates nothing) and an `import_images` job
  (`params.labeled`) imports the files as any import does (masks kept) and sets each image's class. Provenance
  (there is no "imported" provenance): the label is `human` with `via: import`, because a person chose the mapping. An image that
  already has a different class keeps it unless `replace` was chosen; the same file found in two classes keeps the first.
  **What the labels are for** (`purpose`, see 3.2): `teach_some` (the default: `per_class` images of each class, 10
  unless the request says another number, become examples and every other labelled image is kept as a
  reference label), `measure_all` (every label is a reference) or `teach_all`. The draw (`data/importing/reference_split.py`) is
  random and stratified by class, spreads the examples of a class over the import folders (one image of each
  folder in turn) but takes a near-duplicate group by embedding whole (all its images teach or all are kept to
  measure, only the last group taken may be split), ranks each image by a hash of the seed and its id (so the same dataset gives the same examples
  in any order and importing it again keeps the choice) and uses the seed of the project unless the request gives
  `seed`; near-duplicate groups by embedding replace the folder when embeddings exist. An image taught by the
  import has no reference, and one already taught by an earlier import with the same class is not made a
  reference by a later one.
  The job result is the usual `counts` plus `labels`: `set`, `replaced`, `kept`, `same`, `in_import`, `unlabeled`,
  `to_label` (images that get a class) and `pending` (how many a cancel left without it), `purpose`, `per_class`, `seed`, `taught`, `reference`, `skipped`, `classes_created`, `classes_empty` (a new class no image got is dropped at the end of the job, not kept empty; a cancelled job keeps its classes), `conflicts` (up to 200 of `{image, from, to, kept}`) and, for a CSV, `missing`. The
  progress is that of the import; a cancel keeps what was imported and labelled, and the report says how many images got their class and how many did not (importing the same dataset again finishes them).
- **Export** (`data/export/dataset_export.py`, `POST /projects/{id}/export`, job `export_dataset`): `type` (default
  `classification`, or the first type of a project without it: its classes and labels are exported; the manifest and the job `params` name it), `scope` (`all`, `labeled`,
  `selected` + `ids`), `layout` (`folders`: `images/<class>/<file>`, `_unlabeled` for no class; `csv`: every image in
  `images/`), `reference` (the images kept to measure, which have no class of their own: `labeled` leaves them out and
  the manifest and the job result count them as `kept_to_measure_left_out`; with `reference` they are exported, in
  `reference/<class>/` for class folders, `data/export/held_back.py`) and `masks` (a sibling `masks/` tree with the name of the image and the extension of the mask, so a
  re-import pairs them). Both layouts write `labels.csv` (`image_id,file,class_id,class_name,source`, UTF-8 with BOM, plus `reference_class_id,reference_class_name` when an image has a class kept to measure (the import also reads the `reference_class` of an older export), then `tags` when an image has a tag: its tags sorted without regard to case, joined by `;`; COCO, YOLO and CVAT ignore tags) and
  `manifest.json` (`format_version`, project, `type`, classes with colours and counts, scope, layout, app version, export time;
  no path). The folder must be new or empty and outside the workspace (`export_folder_not_empty`,
  `path_inside_workspace`); files are created with exclusive mode, so nothing is ever overwritten. File names
  are kept (made safe for Windows, real extension, `_2`, `_3` on a clash ignoring case). The images are fixed when the
  export is queued; the project is marked busy while it runs; a cancel, a full disk or a write error removes everything
  the job created. An image whose original is missing from the store is left out whole and listed (`failed`).
- Round trip (tested): exporting and importing the folders or the CSV into a new project gives the same images (by
  hash), the same class names and the same label per image.
- **Export of boxes** (`type: detection`, `format`: `coco`, `yolo` or `cvat`; `coco` when none; `layout` and `masks`
  do not apply). The same job, scopes, task limit, naming, busy mark and rollback as above; `data/formats/boxes.py` builds
  the files. `images/<file>` flat, and: **COCO** `annotations.json` (`images` with the real size, `annotations` with
  `bbox` in pixels, `area`, `iscrowd: 0`, `attributes` (`{"occluded": true, ...}`, only for a box with flags), `categories` with ids from 1 in the order of the classes; every image of the
  export is listed); **YOLO** `labels/<stem>.txt` (`class cx cy w h`, relative, classes from 0), `classes.txt` and
  `data.yaml` (a class imported from a YOLO folder with a names file keeps its number there, the numbers no class has
  keep the names of that file and a class added later comes after them; classes named only by whole numbers keep
  those numbers; any other class is numbered by position and the export result counts them in `renumbered`; the stems of the images are unique so a label never belongs to two images; an image nobody labelled has no
  label file; an image marked `complete` with no box has an empty one); **CVAT** `annotations.xml` (CVAT for images 1.1:
  the labels with the colours of the classes, one `<image>` per image and one `<box>` per box with the corners in
  pixels, `occluded` and an `<attribute>` for `truncated` and `difficult`); **VOC** `annotations/<stem>.xml` (Pascal VOC, one file per labelled image with its `<filename>`, `<size>` and an
  `<object>` with `name` and `bndbox` in pixels per box, `data/formats/voc.py`; an image nobody labelled has no file,
  one marked `complete` with no box has a file with no object; `truncated` and `difficult` are 1 for a flagged box
  and 0 otherwise, `occluded` is written when on); **LabelMe** `annotations/<stem>.json` (`data/formats/labelme.py`: `imagePath` `../images/<name>`, `imageData` null,
  one `rectangle` of two corners in pixels per box; for polygons one `polygon` per object, a hole joined by a seam as
  YOLO-seg does and a mask traced into a polygon per part, counted in `multipart`; no file for an unlabelled image, an
  empty `shapes` for a complete image with nothing). `manifest.json` adds `format` and the boxes per class (`classes[].boxes`, `counts.boxes`); `labels.csv` is not
  written. Only the label's boxes are exported, unless the body has `reference: true` (`ExportOptions.include_reference`): an image whose label has no box and that keeps reference boxes (an import kept it to measure) then leaves with them and with their `complete` mark, and an image whose label has boxes keeps its own. The coordinates are written
  with enough digits to come back to the same `1e-6` of the image. What a format cannot say is lost on a round trip:
  `complete` and `absent` are not written: an image with no box comes back as No object when the import says the files
  list every object (the default), and an image that was In progress comes back Complete. Round trip (tested for each format): export, import into a new project and
  the boxes are the same (class name and every coordinate).
- **Training set split** (`data/export/split.py`, `data/export/split_preview.py`): splits the labelled images of a
  type (a label and no suggestion left to answer, as `scope: labeled`; excluded images never) into `train`, `val`
  and `test` by share (default 70, 15, 15; they add up to 100 and train has one, else 422 `split_shares`).
  Stratified by class by default (iterative stratification: units from the rarest class to the most common, each
  to the part that still wants the most of its rarest class; an image of boxes, polygons or masks counts for each
  of its classes, an image with no object in a stratum of its own). Grouped by default: a unit is the images
  linked by a near-duplicate group (`groups.json`, `data/groups.py`) or by an import batch (the import folder,
  `ImageRecord.group`); a folder that holds every image of one of its classes (a class folder) or that is larger
  than the smallest of `val` and `test` (a flat dataset folder) is no batch and is not kept together. The images
  kept to measure are left out, or with `measure` go to `test` only, with every image grouped with them. The order
  of the units is a hash of the seed and their smallest image id, so the same seed and labels give the same split
  whatever the order of the images. `POST /projects/{id}/export/split-preview` (`type`, `train`, `val`, `test`,
  `seed`: the seed of the project when none, `stratify`, `group`, `measure`) writes nothing and answers `seed`,
  `shares`, `units`, `parts` (per part `images`, `classes`: images per class id, `no_object`), `classes` (`id`,
  `name`) and `few`: `{class, part, images}` for each class with fewer than `minimum` (3) images in a part with a
  share. An empty type gives zeros and no warning.
- **Results export** (`data/export/results.py`, `data/export/results_objects.py`,
  `POST /projects/{id}/export/results`, job `export_dataset` with `params.layout: results`): the answers of the
  model for the images nobody labelled, read from their suggestions, for `scope` `all` or `selected` (`ids`),
  narrowed by `task` and `tag`. It copies no image and writes `results.csv` (`image_id`, `file`, `answer`,
  `level` in words, `score`, `anomaly_score` for anomaly, `version`; for boxes, polygons and masks the objects
  per level) and `results.json`; boxes, polygons and masks also get `results_coco.json` (COCO with `score` and,
  for masks, `segmentation` traced from the PNG). An image kept to measure never gives its answer: the result
  counts it as `kept_to_measure_left_out`, and the chosen images without an answer as `without_answer`.
- **Training set export** (`data/export/training_set.py`, `data/export/training_manifest.py`,
  `POST /projects/{id}/export/training-set`, job `export_dataset` with `params.layout: training_set`): the body of
  the preview plus `folder` and `confirmed` (the folder is checked as for the export: new or empty, outside the
  workspace; nothing is sent anywhere). It splits the images the preview counts and writes, for `classification`,
  `train/`, `val/` and `test/`, each with one folder per class (`_unlabeled` for an image with no class; an
  image kept to measure is in the folder of its class, in `test`), with the file names, exclusive writes and
  rollback of the export of class folders. `manifest.json` (`format_version`, `kind: training_set`, project id
  and name, `type`, `layout`, `split`: seed, shares, stratify, group, measure; `classes`: id, name, folder and
  images per part in the order of the type; `parts`: folder, images, unlabeled, files and `sha256`;
  `file_list_hash`; `app_version`) has no time and no path. `sha256` is the SHA-256 of the paths of the part's
  files from the export folder, with `/`, sorted by code point, each followed by a newline, in UTF-8, so it can
  be checked without the app. Class folders are named in the order of the classes of the type and files in the
  order of the image ids, so the same seed and labels give the same files byte for byte (tested). A type of
  boxes (`detection`, `data/export/training_boxes.py`) takes `format`: `coco` (default) writes
  `<part>/images/<file>` and `<part>/annotations.json` (category ids from 1), `yolo` writes
  `<part>/images/<file>` and `<part>/labels/<stem>.txt` (`class cx cy w h`, relative) with `classes.txt` and a
  `data.yaml` at the top (`<part>: <part>/images` for each part with images, `names`); each part has the layout
  of the export of boxes, so it imports back on its own, and an image kept to measure leaves with the boxes it
  is kept with. For boxes the manifest has `format`, each class counts its `boxes` per part (no `folder`;
  the YOLO class number is its position, the COCO category id its position plus one), and a part's `sha256`
  covers its label files too. A type of polygons and masks (`segmentation`, `data/export/training_masks.py`)
  takes `format: masks` (the default) and `output`: `semantic` (default; `<part>/masks/<stem>.png` with the
  class of each pixel, 0 the background, and `<part>/classes.txt` starting with `background`) or `instance`
  (the object of each pixel, plus `<part>/instances.json`); each part imports back on its own, polygons are drawn
  into the PNG, the manifest has `output` and counts `shapes` per class and part, and an image kept to measure
  leaves with its reference objects (`ExportOptions.include_reference` now covers polygons and masks too).
  `anomaly` keeps class folders in the layout of MVTec AD: the Normal class is the folder `good`, each defect
  class its own folder, and the masks kept with an image go to `<part>/ground_truth/<class folder>/<stem>_mask.png`
  (`_mask2`... for more), which the import of class folders pairs with the image again (tested). The
  classification of a project with several classes per image cannot sort an image into one folder: each part is
  `<part>/images/<file>` with `<part>/labels.csv` (the columns of the export with a CSV, every class of an image
  joined by `;`, `_none` for "None of these"), the manifest has `layout: csv`, no `folder` per class and
  `none_of_these` per part, and each part imports back on its own as a labelled CSV. A format a type
  is not written in answers 422 `training_set_format`; a type with no labelled image 422 `nothing_to_export`.
- **Data of a version** (`ml/versions/version_set.py`, `POST /projects/{id}/types/{type}/models/{n}/export-data`,
  body `folder`, `confirmed`, `format`, `output` as for a training set; job `export_dataset` with `params.layout:
  training_set` and `params.version`): a version keeps next to its card the ids of the images it learned from
  (`support.json`) and, from now on, of the images kept to measure when it was made (`check.json`, written by
  `write_card` from `models.check_ids(entries)` in each learner). The export writes the first in `train`, the second
  in `test` and leaves `val` empty, with the labels they have now and the writer of the training set
  (`training_set.plan_parts`, `queue_training_plan`). The `split` of its manifest is `version`, `teaching`, `check`,
  `check_from` (`version`, or `now` for a version made before `check.json`: the images kept to measure now) and
  `missing` (images of the version deleted or without a label since). A version without `support.json` answers 422
  `version_data_missing`; a number the type does not have 404 `model_not_found`.

#### Boxes: import from COCO, YOLO, CVAT XML, Pascal VOC and LabelMe

Images with boxes follow the same steps as the labelled import, for a project with the `detection` type
(`data/importing/detection/box_import.py`; the readers are in `data/formats/`, one module per format (`coco.py`, `yolo.py`,
`cvat.py`, `voc.py`, `labelme.py`), which turn a source into a `BoxScan`: the images the file lists that exist, with the boxes of each, already relative).

- **Sources.** COCO: a `.json` (`images`, `annotations`, `categories`; `bbox` in pixels; `iscrowd` reads as the flag `difficult`, and `occluded`, `truncated`, `difficult` are read from the annotation or its `attributes`). YOLO: a
  folder (labels next to the images or in a mirrored `labels` folder; names from `classes.txt`, `obj.names` or the
  `names` of a `data.yaml`; without them the class number is the name; a polygon line is refused as `box_shape`, unless `polygons_as_boxes` (preview and import body, YOLO only) reads it as the smallest box that holds its points; an image with no label
  file is not imported and is counted, `unlisted`). CVAT XML: "CVAT for images 1.1" with `<box>` (other shapes refused;
  a video export or a file with a DOCTYPE or an entity is refused: the tree is built from the events of expat, which
  reports the declaration before it is used). Pascal VOC (`format: voc`): a folder of XML files (every `.xml` under it,
  told from YOLO when the folder has XML and no `.txt`) or one XML, one `<annotation>` per image with `<object>` and
  `<bndbox>` in pixels; the image is the `<filename>` (else the stem of the XML) looked for as below and beside an
  `images` or `JPEGImages` folder next to the XML folder. The XML is read by the parser of the CVAT import
  (`parse_xml`), so a DOCTYPE or an entity in any file refuses the source (`box_file_unsafe`); a file that is not XML
  or not an `<annotation>` is named in `unreadable` and skipped (alone it is refused). An object drawn as a `<polygon>`
  is `box_shape`. `<difficult>`, `<truncated>` and `<occluded>` set to 1 are flags of the box. In every format the flags
  go with the box (`BoxInput.flags`; `PlannedImage.boxes` are `(class, bbox, flags)`) and are counted by flag in `flags` in the preview and
  in the report of the job. CVAT reads `occluded` and `<attribute>`s named like a flag; LabelMe reads the `flags` object of a
  shape; a polygon (segmentation import) keeps them the same way.
  LabelMe (`format: labelme`): a folder of JSON files (told from YOLO and VOC when it has JSON and no `.txt` or `.xml`; a
  single file must name the format, because a `.json` file is COCO) or one file; the files are read by
  `data/formats/labelme.py` for boxes and polygons alike. A `rectangle` (two opposite corners in pixels) is a box; a `polygon`,
  `circle`, `line`, `linestrip`, `point`, `mask` or any other shape is `box_shape`; a rectangle with no label or bad
  points is `box_invalid`. `imageData` is never needed or decoded and `imageWidth`/`imageHeight` are never trusted: the
  image is the `imagePath` (a Windows path works), else the stem of the JSON, looked for as for VOC. A file that is not
  a LabelMe object with a list of `shapes` is named in `unreadable` and skipped (alone it is refused). The images are looked for next to the file, under `images` there, in an `images` folder beside its folder, in
  `images_folder` and, when exactly one image has the file name, anywhere under those folders; never outside them.
  Coordinates are converted with the size the app shows for the image (header only, EXIF orientation applied), then
  clamped when applied; a box with no area or entirely outside is refused (`box_degenerate`, `box_outside`), a polygon or
  mask `box_shape`, a malformed one `box_invalid`, a YOLO label file that is not text (or too large) `box_unreadable` (its image is imported with no box and the preview names the file in `unreadable`), a box whose category (COCO) or class number (YOLO) is not among the names the source declares `box_category_unknown` (no class is made from the number; a source with no names at all still names classes by number) and a COCO annotation of an image the file does not list `box_image_unlisted`. None of them stops the import: they are
  counted by reason and the first 200 are listed with their image.
- **`complete`.** The option `all_listed` (body field, on by default; in the preview "These files list every object in
  each image") says that the files are exhaustive, as COCO, YOLO and CVAT annotations are by convention. When it is on,
  an image with boxes is marked `complete` (Complete) and an image the file lists with no box (an empty YOLO `.txt`, a
  COCO image with no annotation, a CVAT image with no shape) is marked `complete` with no box (No object). An image is
  not marked when the reader refused one of its shapes, or when it had boxes and every one was ignored: objects of it
  are missing. When the option is off, the images with boxes stay In progress and an image with no box stays to label.
  Only Complete and No object images teach detection.
- **Preview** (`POST .../labeled-import/boxes/preview`, a dry run): the names with their boxes and images, the images
  with and without boxes, how many would be marked complete, the refused boxes by reason, the images not found
  (`missing`), the names the file declares and the same name suggestions as the import with classes (existing class by
  name, new class, optional shared prefix).
- **Apply** (`POST .../labeled-import/boxes`): `choices` (`existing`, `new`, `ignore`; a name with no choice is ignored,
  its boxes are counted in `skipped`), `conflicts` (`keep` or `replace` a different label an image already has),
  `purpose` (`teach_some` by default, `measure_all`, `teach_all`), `per_class`, `seed`, `task_name`, `job_size`. The
  boxes that teach are `human` with `via: import` (`Labels.import_box_batch`); the others are kept in the hidden `reference`
  block (`Labels.import_box_reference_batch`, 3.2), so Label never shows them and the training view never reads them. The draw
  (`reference_split.choose_taught_sets`, also for polygons and masks) counts an image for every class it shows: the
  classes are served from the rarest, each gets `per_class` images when the import has them, and images whose other
  classes still need examples come first; an image with no box is drawn apart. Which kinds of image (sets of classes)
  teach depends only on their counts, so the preview sends them (`sets`) and the dialog counts the split as the apply
  does; inside a kind it is the same reproducible draw as for classes. The job result is the usual `counts` plus `labels`
  (`set`, `replaced`, `kept`, `same`, `unlabeled`, `in_import`, `taught`, `reference`, `boxes`, `reference_boxes`,
  `complete`, `refused`, `refused_items`, `merged` (a picture listed under two names: the boxes of both are joined), `skipped`, `classes_created`, `conflicts` with box counts, `missing`,
  `unlisted`, `purpose`, `per_class`, `seed`, `format`).

#### Polygons and masks: import from COCO, YOLO-seg, CVAT XML, LabelMe and mask PNG

The segmentation type follows the same steps as boxes (`data/importing/segmentation/shape_import.py`; the readers are
the same format modules (`coco.py`, `yolo.py`, `cvat.py`, `labelme.py` and `masks.py`), which turn a source into a `ShapeScan`: the
images found, with the shapes of each by class name in the order of the source; `shape_scan.py` turns a shape into
pixels only when it is needed, so a large file is never held as masks in memory).

- **Sources.** COCO: `segmentation` as polygons in pixels (the parts of one object are joined), uncompressed or
  compressed RLE (the string of the COCO API is decoded here), `iscrowd` read. YOLO-seg: a folder as for YOLO, each line
  `class x1 y1 x2 y2 ...` relative (a box line is refused). CVAT XML 1.1: `<polygon>` and `<mask>` (runs inside its box,
  row by row); other shapes are refused, `<tag>` ignored; the same XML safety as for boxes. LabelMe (`format: labelme`, a folder or one file, read as for boxes): a `polygon` (three points or more) is a region; a `rectangle`, `circle`, `line`, `linestrip`, `point` or `mask` is `shape_kind`. Mask PNG: a folder whose
  masks are paired with the images as an import pairs them (3.1); each pixel value other than 0 is a region named by
  `classes.txt`, `obj.names` or a `data.yaml` (value 0 first) or by its number; an image with no mask is `unlisted`.
- **What is stored.** Each object is kept: a polygon of one ring stays a polygon (clamped; one
  with more than 10,000 vertices becomes a mask), a polygon in several parts, a run-length and a region of a mask file
  become masks (a region of a mask file gives one object per part); a crowd region is refused (`shape_crowd`).
  Overlapping objects are kept; the source order (CVAT `z_order` then document order, COCO annotation id, YOLO-seg
  line order) is the order of the objects of the image.
- **Refused shapes**: `shape_kind` (a box, line, points or another shape that is not a region), `shape_invalid` (too
  few points, values that are not numbers, a run-length or mask file that does not fit the image), `shape_crowd`,
  `shape_empty` (no pixel inside the image, checked on apply). They are counted and the first 200 listed with their
  image; `complete` and `all_listed` work as for boxes.
- **Preview** (`POST .../labeled-import/shapes/preview`, `format` and a segmentation `type` required): the names with
  their shapes and images and whether the source declares them (`known`: a value or class number with no name is
  unknown), the images with and without shapes, `polygons` and `masks` and the
  refused shapes by reason.
- **Apply** (`POST .../labeled-import/shapes`): the body of the import with boxes. The job (`params.source: shapes`)
  writes examples with `Labels.import_shape_batch` and references with `Labels.import_shape_reference_batch`; the result `labels`
  has the counts of boxes with `objects` and `reference_objects` instead of boxes, and `shapes: true`. A second import of the same source changes nothing (`same`). Round trip (tested for the four
  formats): the IoU of each object with what was written is above 0.99.

### 3.3 Embedding cache

Shared networks are **components** (`ml/components/<id>.json`, read by `ml/catalog/components.py` without torch): the
preprocessing, the output, the worker module and, per variant, the timm model and the pinned weights. Today
there is one, `dinov2` (ViT-S/14 by default on CPU, ViT-B/14 on CUDA and MPS, Apache-2.0).

- Cache key = `extractor_fp` = the first 16 hex digits of the SHA-256 of the canonical JSON of `{component,
  component_version, variant, model, weights_sha256, dim, size, decode_mode, resize, interpolation, mean, std,
  token, normalise, dtype}` (`components.extractor_description`). **Decode mode and preprocessing are part of the
  fingerprint**: changing the size, the resize policy, the filter or the normalisation creates another directory;
  nothing is "half old".
- Preprocessing of `dinov2`: decode `rgb8_exif` (Pillow, EXIF orientation applied, 8-bit RGB; 16-bit and float
  images scaled to 8 bits, grey repeated), resize `squash` (the whole image to `size x size`, bicubic, nothing
  cropped, so a defect near the border stays in the input), ImageNet mean and std. `size` is 224 by default, 448
  or 672 on request (multiples of 14). `Image.draft()` is not used.
- Vector = the **CLS token** after the last norm, fp32, **L2-normalised** by the worker and checked again before
  it is committed. DINOv2's image-level objective is on the CLS token and the paper evaluates k-NN and linear
  classifiers on it; mean-pooled patches are left to the dense heads, which will read patches themselves.
- Workspace level, not project level: the key is `(image_id, extractor_fp)` and the image id is the hash of the
  bytes, so the same image in two projects is embedded once.
- **Atomic segments** (`EmbeddingStore`, `ml/embeddings/embeddings.py`, NumPy only): vectors written to a temporary file and
  moved into place, then the commit `.json` the same way; only a segment with its commit counts. Segment names
  are random, so two device lanes can add to the same extractor at once. Files left by an unfinished write are
  ignored and removed after an hour (`prune`). Reads use `mmap`.
- The worker writes a segment every 4 batches (64 images on CPU for ViT-S) into its run folder and announces
  it with a `segment` line; the server commits it to the cache at once (`embed.SegmentSink`), so a cancel or a
  crash keeps every finished segment. `EmbeddingStore.missing(ids)` makes every `embed` job incremental.
- Numerics: results depend on batch size and thread count (BLAS summation order), so embeddings compare with
  `allclose(atol ~1e-5)`, never bit for bit.

#### 3.3.1 Weights

Weights are downloaded only from the catalogues of the components (repository on the Hugging Face hub, pinned
commit, SHA-256, size, licence) and only with consent: a job that needs a download is refused before it is
queued with `weights_consent_required` (409), whose params carry `bytes`, `mb` and `licence`, so the interface
can show the size before asking; the request then repeats with `consent: true`. A request that carries the
header `X-Consent-Probe` (the interface always does, because a browser logs every 4xx as a console error) gets the
consent codes (`weights_`, `example_`, `install_` and `uninstall_consent_required`) with status 200 and the header
`X-Consent-Needed: 1` instead of 409; the body is the same. The download streams to
`<file>.part`, is hashed on the way, and is moved into `cache/weights/` only when size and SHA-256 match
(`weights_checksum_mismatch` otherwise, `weights_download_failed` on a network failure; nothing is kept). It
stops before writing past the expected size, and follows a redirect only over https to the hub, its CDN or the
hosts the catalogue downloads from (`weights.ALLOWED_DOMAINS`); another redirect fails the download. A
cancel stops between chunks and deletes the partial file. The worker never downloads: timm reads the cached file
(`pretrained_cfg_overlay`). The timm checkpoint config still carries an older `cc-by-nc-4.0` tag; the DINOv2
repository and the model card are Apache-2.0, which is what the catalogue records.

### 3.4 Support set, snapshots, check set

- The support is **derived**, never stored as truth: `support(project) = {image -> class}` computed from `labels/`
  with the policy (`human`, `corrected`, `confirmed`; never `accepted_batch`) minus the check
  set. `support_fp` = hash of sorted `(image_id, class_id, label_hash)`.
- **Snapshot** `snapshots/s<N>.json`: `{role, image_ids, label_hashes, classes, groups, created, fp}`, immutable.
  - `check`: the **check set**. Random, stratified by class and by group, about 20% with a per-type floor,
    labelled **blind** (no suggestion shown). Never used to tune the head, lambda, the threshold or the "risk"
    slider (those use cross-validation on the support). Below the floor the verdict is
    "Not enough data". With few labelled images (under about 30) the UI offers cross-validation instead of a hold-out.
  - Correcting a check label creates `s<N+1>`, marks it "not comparable with s<N>" and records
    `label_changed_after_prediction` if the person had seen the model's prediction.
  - `train`: what a fine-tuning consumed (replay = the whole support minus the check set, class-balanced).
- `m<N>/support.json` copies the support: rebuilding `head.npz` from it plus the embeddings reproduces the model.
- A lockbox (extra untouched set) only makes sense from about 60 labelled images; below that it is not reserved.

### 3.5 Groups and near-duplicates

- Near-duplicate groups by embedding (`data/groups.py`): images whose cosines are all >= `threshold`, two by two
  (the connected components of the relation, split so that a chain is not one group), between the cached vectors of a project's images (0.95 by default; how it was chosen is in
  [evaluation.md](models/evaluation.md#5-near-duplicate-groups-in-practice)). The group id is the smallest image id
  of the group. The `embed` job computes them after every run (also when nothing was missing) and writes
  `projects/<id>/groups.json`; `GET /projects/{id}/ml/groups` gives the group of each image.
- The labelled import draws its examples over groups: an image's group is its near-duplicate group when the
  project has one for it, else its import folder (`reference_split.group_of`), so a project without embeddings
  draws exactly as before.
- Minimums count **groups**, not images ("N groups"). Cross-validation on the
  support is group k-fold, otherwise the learning curve leaks.

### 3.6 Most useful order (active learning)

Each learning from examples keeps, next to its answers, the order in which labelling its images teaches most:
`models/m<N>/order.json` `{"format_version": 1, "images": [["<image id>", "<reason>"], ...]}`, most useful
first, with the reason `unsure`, `looks_new`, `variety` or null (`ml/embeddings/ranking.py`, method and measure in
[models/classification.md](models/classification.md#most-useful-first-which-image-to-label-next)). It is
computed in the learning job (the embeddings, margins, levels and groups are in hand), never in a request. The
images kept to measure are left out before ranking, so the order of every other image does not depend on them.
A detection version by example keeps one too, from the regions it cached (`ml/detection/box_order.py`, farthest first from
the support, one image per near-duplicate group first, reason `variety`; measured in
[models/detection.md](models/detection.md#rejections-and-order-measured)).
A version of the anomaly type keeps none: its order (`ml/anomaly/order.py`, closeness to the threshold mixed
with variety) did not save labels against random order in the replay, so it is off and the list keeps its
default ([models/anomaly.md](models/anomaly.md#most-useful-first)).
A version of the segmentation type keeps none either: its order (`ml/segmentation/region_order.py`, most uncertain cells of the
region file first) did not save labels steadily in the replay, so it is off
([models/segmentation.md](models/segmentation.md#most-useful-first)).
`GET .../images?suggested=...&sort=useful` reads the order of the version whose suggestions are shown (the
current one, else the newest), keeps the filter and the total as they are, drops what is labelled since (the
filter does), lists the images the file does not hold after it in import order and the images kept to measure
last in import order. The order is not recomputed per label: the next learning writes a new one.

### 3.7 Project archive

A whole project can be written into one `.zip` (`archive/`), to back it up, hand it to someone or move it
to another computer. The archive holds `manifest.json` (written last) and the files of the project folder under
`project/`, at their place in it:

- **In**: `project.json` (types and classes), `images.json`, `tasks.json`, tags, marks, saved views,
  exclusions, the image trash, `groups.json`, the label files (with their provenance and the images kept to
  measure) and the mask files they point at, the curation files, `snapshots/`, and `models/`: every saved
  version (card, examples, check set, answers, order, measure), the run logs, the current versions, the retired
  numbers and the setting of learning on its own.
- **Out**, counted by reason in `skipped`: caches (`cache/`, `tmp/`, `checkpoint/`, `labels.index.json`, the
  stored layouts of the similarity map `curation/map-<fp>.npz` and `curation/pca-<fp>.npz`, all rebuilt by the
  app; an older archive that carries the layouts still imports), embedding vectors (never exported), logs (`*.log`, `*.txt`), unfinished files
  (temporary files, `spec.json`, `cancel`, a version folder without a card) and unknown kinds of file.
- **Images, by choice** (`archive/media.py`): the originals as `images/<image id><ext>` and the masks
  that came with them as `images/masks/<mask id><ext>`, copied from the image store a piece at a time and
  stored uncompressed. An original the store has lost is counted as `image_missing`. Without images,
  `content.images` is false and an import reports them as missing.
- **Weights, by choice**: the files of the model of each version (its `artefact` and its `weights/` folder),
  otherwise counted as `weights` in `skipped`. The manifest lists in `weights`, per version, its family, its
  files, the licences of the code and the weights (from the card, or from the catalogue of families for a card
  without them) and `research_only`.
- **Manifest**: `format` (`continuous-learning-project`), `format_version` (1; a reader refuses a newer one),
  `app_version`, `created`, `project` (id, name, description, types), `counts` (`images`, `classes`, `labels`,
  `references`, `tags`, `snapshots`, `versions`, `runs`), `content` (whether the images and the weights are in),
  `skipped`, `weights` and `files` (path, SHA-256 and size of every other file of the archive).
- **No local path, no user name.** Every JSON value is cleaned on the way (`archive/scrub.py`): a value
  that is a path keeps its last part (the `source` of an image becomes its file name), a path inside a text keeps
  its last part, the `group` of an image becomes `folder-1`, `folder-2`, ... (one name per folder in the whole
  archive, so the images of a folder still draw together; near-duplicate groups stay), and the name of the user
  of the computer becomes `user`.
- **Import** (`reader.py`, `importer.py`): the manifest and every hash are checked before anything is
  written. A file that is not a project archive, has an unsafe name inside (`..`, an absolute or drive path, a
  backslash), lists a file an export never writes (an image or mask not named `<id><ext>` right under
  `images/` or `images/masks/`, a project file of another kind or in another folder) or misses
  `project/project.json` is refused (`archive_invalid`); a newer `format_version` is
  refused with `found` and `supported` (`archive_newer_format`); a missing, unlisted or changed file, or an
  image not named after the hash of its bytes, is refused (`archive_damaged`). A refused archive changes
  nothing.
- An import always creates a **new** project (the next project id; the name of the archive, or `Name (2)`,
  ... when it is taken) and never writes into an existing one. Class, task, image, box and shape ids and the
  numbers of versions, runs and snapshots are kept with `models/retired.json`, so no number is given again.
  The job ids come from a counter of the workspace, so each one gets a new id from the job counter, in the
  order of the old ones (`remap.py`): every `job` and `run` value that names it changes and the run logs are
  renamed. `project.json` is written last and read back; images go into the store only when it lacks them.
  A cancel or a failure removes the new project folder and the images it added.
- The **report** gives `restored` (the counts measured on what was written; `images`: the originals the store
  now holds) and `skipped` (`images_missing`, `weights_missing` for versions without the files of their model,
  and the reasons the export left files out).
- **Jobs** (`jobs.py`): `export_project` (on the project; refused at once when the file exists,
  `archive_exists`, or its folder does not, `archive_folder_not_found`) and `import_project` (no project until
  it ends; the manifest is read before it is queued, so a wrong file is refused at once). Both have Cancel,
  report their progress by file (the import by phase: `check`, `project`, `images`) and keep only the file
  name in their parameters.
- The files are read under the lock of the project, so the labels are taken at one moment. The archive is
  written to `<name>.part` and renamed when complete; a cancel or a failure removes it, and an existing file is
  never overwritten (`archive_exists`, 409).
- **Routes** (`web/api/projects/archive_api.py`): `GET /api/projects/{id}/archive/weights` lists the weights an
  export would add, version by version, with the family, its name and the licences (`preview.py`, the same plan
  as the writer); `POST /api/projects/{id}/archive` takes a folder that exists, outside the workspace, with
  `images` and `weights` (both off by default) and names the file after the project, with a free name (`Name.zip`,
  `Name (2).zip`, ...); `POST /api/archives/import` takes the absolute path of the `.zip`. Both answer 202 with
  the job. The picker of paths lists `.zip` files (`GET /api/browse?files=zip`).

---

## 4. Model versions, registry, verdict

### 4.1 Two layers

1. **Live memory (no training).** Frozen embeddings + head. The head is **recomputed from scratch on every
   update** (float64, centred features, bias term, Cholesky on `G + lambda I`, never an explicit inverse). No
   `XᵀX` downdates: with small n a refit is cheap, and removal or relabel by subtraction accumulates error. Class
   weights change globally when counts change, which also breaks incremental sums. Revisit incremental updates
   only if `bench` shows a refit is slow, and then validate against the recompute with a test.
   - When n < M (the usual case), solve in the **dual form** (`K = ΦΦᵀ`, n x n) and get leave-one-out lambda
     selection from the hat-matrix diagonal.
   - Nothing is versioned per click.
2. **Saved versions.** When a round closes or on request, `m<N>` is a candidate: `fit` + evaluation on the check
   set. Fine-tuning uses the same versions (`ml/learning/finetune.py`): each training learns from the whole support
   (full replay), so a new version never forgets the classes of the previous ones.

Today a version is `models/m<N>/` with its card, the answers it gave to every image nobody labelled
(`answers.json`), the ids of the images it learned from (`support.json`, written with the card, so the card can say how many of them no longer exist after a delete: `support_missing` in `GET .../models`, null for a version made before the list was kept) and, for a fine-tuned one, its weights; `models/current.json` names the current version of
each type, chosen by a person (`POST .../models/{n}/current`); while none was chosen, the newest learning by
examples writes the suggestions (`ml/versions/versions.py`).

**Measure again** (`POST .../models/{n}/measure`, the job `ml_measure`, `ml/detection/measure.py` and
`ml/segmentation/measuring.py`) measures a version of boxes, polygons or masks on the reference images still in the
evaluation now, and keeps the result in `measure.json` (the card never changes). It predicts only to measure, so
before the worker starts it chooses the images it measures: a large reference is cut to the frozen, stratified
subset of at most 300 images, the pick of the measure (`choose_subset` in `ml/measure/boxes.py`, from the ids and
the reference classes). The worker is asked for those images only, the progress of the job counts them, and the
measure takes them without choosing again and records `subset` with `total` (the reference images), `used` and `cap`.
A training predicts every image nobody labelled anyway (its suggestions), so it picks the subset among the images
it answered: the same images unless the worker could not read one
([models/evaluation.md](models/evaluation.md#measure-again)). The pick depends only on the reference, so a job that
resumes after a restart (5.1) asks for the same images and keeps the files it had written.

**Runs** (`models/runs/<job>.json`, `ml/versions/versions.py`): every learning of a type writes its log from the start through
`RunLog`, a learning from examples (`kind: memory`) and a training (`kind: finetune`, with its history per epoch):
`seq` (per type, from 1, never reused), `origin` (`train`, or `rebuilt` for a version made before runs were kept,
whose run is rebuilt from its card when the app starts or the project is imported, key `m<N>` when the card has no
job), `state`, `step`, `support`, `error` and `model`. A run left `running` by a closed app becomes `failed` with
`interrupted` when the app starts, its `finished` being the last time its job was written, and a run whose job ended
without writing its end gets the state and error of the job (`close_ended_run`); `GET .../runs` only reads; a run whose job resumes (5.1) stays `running`: the job keeps its id,
so it writes the same log, keeps its `seq` and replaces the epochs it logs again. The measure, the
suggestions and the warnings (`warned`, `params_used`, 4.2) of a run are read from the card of its version, never copied.
`GET .../runs?limit=&before=` pages by `seq` (`{runs, total, next}`), `GET .../runs/{job}` gives one run with its
history, and the cards carry `run` (`{job, seq}`). A cancelled or failed run carries `kept_bytes`, what deleting it
frees: `DELETE .../runs/{job}` (or `.../runs/stopped` for all of them, `ml/core/run_delete.py`) removes its job from
the history, its run folder `runs/<job>` (working files and checkpoint), the version it reserved without a card and its
log, and answers `{removed, freed}`; 409 `job_active` while the job waits or runs, 409 `run_not_deletable` for a run
that made a version. Embeddings, thumbnails, downloaded weights and versions stay. The rule `tests/rules/test_every_version_has_a_run.py` holds that every version is the model of exactly
one run.

A version that is not the current one can be deleted (`DELETE .../models/{n}`, `ml/core/delete.py`): its folder goes (card,
ids of its examples, answers, weights) under the lock of the project, with the suggestions of that version still
waiting on the images (every annotation type; `labeling/classes/drop.py`). Labels stay, those that came from an
accepted or corrected suggestion included, and so do the suggestions of other versions and the logs of the
trainings. `GET .../models/{n}/impact` says first what goes (examples, answers, unlabelled images that lose a suggestion), whether
it is the current version (409 `model_is_current`) and whether a queued or running prediction, export or apply job
uses it (409 `model_in_use`, the kinds of the jobs as `reason`). Numbers are never reused: before the folder is
removed the largest number ever used is written to `models/retired.json` (with the largest per annotation type),
and `next_number` counts from it. In the live loop (no version made current) `suggesting_version` gives the newest
version only while no newer one of its type was deleted, so after the newest is deleted the suggestions come from no
version until a new one is made. The
Compare, Evaluate and Versions lists read the cards, so a deleted version simply leaves them; a run log keeps the
number of the version it made and the interface names it as deleted.

A learning takes its number when it is about to write its version (`reserve_number`): it creates `m<N>/` with
`reserved.json` naming its job, and the card removes that file. A job that resumes after a restart takes the same
number again (the folder is emptied of what the first attempt wrote). At start, before any job runs
(`ml/core/resume.py`), the folder of a number whose job does not resume, or an empty folder without
`reserved.json`, is removed: it never was a version, so the next learning gets that number. A folder with a card is
never removed, and a folder without a card that holds files but does not say its job is kept.

Head selection (prototype for 1 to 3 examples per class, ridge from 3, logistic regression as comparison) and
lambda are chosen by cross-validation **on the support**, never on the check set.

### 4.2 Model card (`model.json`, immutable after creation)

```json
{
  "format_version": 1, "n": 5, "type": "classification", "family": "examples",
  "parent": 4, "created": "2026-12-03T09:12:00", "round": 2,
  "backbone": {"id": "dinov2_vitb14", "revision": "<commit>", "sha256": "...", "licence": "Apache-2.0"},
  "head": {"type": "ridge", "params": {"lam": 1.0}, "seed": 7},
  "extractor_fp": "e1f2...", "support_fp": "9ab3...", "config_fp": "77c1...", "check_fp": "s2:3f9d...",
  "repro_fp": "c0de...",
  "env": {"package": "0.4.0", "python": "3.12.4", "numpy": "2.1.0", "torch": "2.9.0", "device": "cuda:0"},
  "counts": {"classes": 4, "support": 62, "per_class": {"1": 20, "2": 15}},
  "metrics": {"snapshot": "s2", "primary": "macro_f1", "value": 0.81, "ci95": [0.72, 0.89], "n_check": 24},
  "warnings": 1, "warned": [{"code": "batch_reduced", "params": {"batch_size": 2, "asked": 4}, "count": 1}],
  "licences": ["Apache-2.0"], "status": "candidate"
}
```

`warnings` counts the `warning` lines (6) of the worker of a training: a fine-tuning of classes, boxes or regions,
and every family of boxes, polygons and masks. `warned` (`ml/versions/card_warnings.py`) keeps the ones meant for the
person, one entry per code with the parameters of its last line and the number of different lines: `batch_reduced`
(`batch_size`, `asked`), `warm_start_skipped` (`reason`), `bank_sampled` (`kept`, `patches`) and `bad_image` (counted
once per image, without its id). A value is a number, a boolean or a short word, never a path, a message or a secret.
A card made before `warned` existed has the count alone, and the API reads it as no warning kept. `params` stay what
the person asked; `GET .../models`, `GET .../models/{n}` and the runs add `warned` and `params_used`, the values the
worker used instead (the batch of `batch_reduced`). A training that resumes with a batch it had halved says so again,
so the card keeps it.

`lineage` (`ml/versions/lineage.py`) is on the card of every version: `app_version`, `packages` (the versions of
the main packages installed in the ML Python, read without importing them) and `weights` (`component`, `variant`,
`repo`, `revision`, `sha256` of each pinned network the version started from). The labels are not kept: the data
export of a version writes the labels the images have now, and its dialog says so.

`status`: `candidate -> current -> archived`, `candidate -> rejected`. Artefacts: `examples` (kB to MB), `finetune`
(+ `weights/`), `bank` (the patch bank of the anomaly type, with its score maps). Same card for all; the registry does not care about the family. The card of
a version made by a pluggable family adds the family id, version and variant
([models/README.md](models/README.md#3-model-versions-across-families)). A model
built on a test backbone carries `fake` in its card and can never be promoted.

Fingerprints (`fp = sha256(canonical JSON)[:16]`):

| Fingerprint | Inputs |
|---|---|
| `extractor_fp` | backbone id, weights revision and sha256, preprocessing (3.3), dtype |
| `support_fp` | sorted `(image_id, class_id, label_hash)` |
| `config_fp` | family, head type and hyper-parameters, project seed, support policy, lambda selection |
| `check_fp` | check snapshot (ids + label hashes) |
| `repro_fp` | `H(extractor_fp, support_fp, config_fp)` |

Same `repro_fp` + same machine = identical `head.npz` for `fit` over already-stored embeddings (single-thread
NumPy for a fixed summation order); across machines `allclose`. LAPACK can differ by CPU instruction set, so
"identical" holds only on one machine.

### 4.3 States, verdict, promotion

```mermaid
stateDiagram-v2
  direction LR
  [*] --> candidate: fit
  candidate --> current: promote (manual)
  candidate --> rejected: reject
  current --> archived: another promoted
  archived --> current: rollback
  rejected --> [*]
```

**Primary metric per annotation type**: classification macro-F1; detection mAP50 (mAP50-95 informative); instance
mask mAP50; semantic mIoU; anomaly image AUROC (AUPRO informative). Fixed before looking at data.

**Verdict** (`verdict.json`), always against a named version and the current check snapshot:

| State | Rule |
|---|---|
| **Better** | paired **cluster** bootstrap (by group, stratified by class, 10,000 resamples, 95% interval) of the primary metric above zero **and** at least 6 favourable discordant pairs (exact two-sided McNemar for classification, shown as confirmation) |
| **Worse in X** | same test for a class with at least 10 check images |
| **No clear difference** | the normal case |
| **Not enough data** | below the floors (at least 10 check images per class, at least 6 discordant pairs available); never approves |
| **Not comparable** | the check snapshot changed (grey) |

- Seed derived from `(project id, version)` so reopening the screen shows identical numbers.
- The interval is labelled approximate under 30 check images (percentile bootstrap is optimistic there).
- The verdict reports how many candidates were evaluated on this snapshot; from 5, "Better" becomes
  "Better, but many candidates tested".
- **New class**: allowed at any time. The verdict compares only classes known to both versions and
  reports the new class separately; if there is no common class it declares a new baseline (no verdict).
- Changing the class set, merging (sum of columns) and deleting a class (needs a destination) are all tested.
- First version: the verdict is informative only (the baseline is "no model").

**Making a version current**: `POST .../models/{n}/current` (`ml/versions/promote.py`, `make_current`) records the choice
in `models/current.json` (`write_current` in `ml/versions/versions.py`) and queues the job that writes its answers as
suggestions. **No code path does it by itself.** Choosing an earlier version again is the same call; nothing is
deleted. A version can be deleted only if it is not the current one.

---

## 5. Jobs, queue, devices

The families that run in the workers, their manifests and the evaluation rules are described in [models/](models/README.md).

### 5.1 Lanes and priority

Lanes: `light` (server threads, short NumPy/Pillow work), `net` (weight downloads, limit 1), and **one lane per
device** (`cpu`, `cuda:N`, `mps`) with limit 1 (a single heavy job per device). `auto` resolves to the lane of
the best detected device at enqueue time: **cuda > mps > cpu**, recorded in the job and the model card, never in
the project config. A machine with a GPU and a CPU can run one job on each.

Priority: `interactive` (0, the person is waiting) > `normal` (1) > `background` (2); FIFO within a priority;
**no preemption**.

| `kind` | What it does | Lane | Priority | Re-enters after crash |
|---|---|---|---|---|
| `import_images` | walk a folder or take spooled uploads; hash, copy, dimensions, thumbnail, dedupe, batches of 32 | light | interactive | waiting: yes; running: it goes on after the files it finished (a folder or uploads) |
| `import_labels`, `export` | formats in section 7 | light | normal | `export`: yes (written again from the start); `import_labels`: no (`interrupted`) |
| `download` | weights at a pinned revision, sha256 check | net | normal | no (`interrupted`) |
| `embed` | only `missing(ids)` | device | interactive if 64 images or fewer, else normal; background for reindex | yes (atomic segments) |
| `fit` | build the head, save candidate, evaluate on check | light | interactive | yes |
| `round` | rank candidates, build the review queue | light | interactive | yes |
| `verdict` | candidate vs current | light (examples) or device | normal | yes |
| `suggest_dense` | boxes or masks by example | device | normal | yes (cancel; nothing is written) |
| `finetune` | periodic fine-tuning with replay and checkpoint | device | normal | yes (`ml_train`, once; it goes on from its last epoch) |
| `learn_and_suggest` (anomaly type) | patch bank (`fit`), scores, levels, measure, suggestions and maps (`predict`) | device | normal | yes (once; it starts again) |
| `ml_export_model` | a version to ONNX: a fine-tuned classification or detection version, a memory classification version (backbone + head), a region version with a dense head (`sem-memory-dense`) or a fine-tuned region version (`sem-finetune-unet`, `sem-finetune-segformer`) | cpu | normal | yes (written again from the start) |
| `gc` | clean cache, merge segments | light | background | yes |
| `ml_env_create`, `ml_install_extra`, `ml_uninstall_extra`, `ml_env_rebuild`, `ml_env_delete` | make the ML environment of the app; `pip install` an extra in the ML Python; remove an extra, rebuild or delete the managed environment (section 10) | cpu | normal | no (one at a time, refused with `ml_env_busy` while any ML job is waiting or running) |

State: `queued -> running -> done | failed | cancelled`. Implemented in `core/scheduler.py`, with the job context and ETA in `core/job_entry.py` and `queue.json` in `core/queue_file.py` (kinds in `data/importing/jobs.py`
and the modules of each job): one worker thread per lane, FIFO, concurrency 1 per lane. The lanes that exist are
`light`, `scan` (the image health measures, which the Curation screen queues by itself, beside the light lane)
and the device lanes `cpu`, `mps` and `cuda:N`; a device lane gets its thread with its first job, and a
job on a device lane records that lane as its `device` (`null` for a light job). A job is a function that gets a `JobContext` (`progress(done, total)` and
`cancelled()`) and returns a JSON result; an `AppError` inside it makes the job `failed` with the error `code`
and `params`, any other exception is logged and becomes `unknown` (no traceback in the API). The record has
`id` (`j0001`, from a workspace counter, never reused), `kind`, `lane`, `project`, `params`, `progress`,
`created`, `started`, `finished`, `result`, `error_code`, `error_params`, `device` and `eta_seconds`
(`queue.json` files without `device` read as before).

`progress` is `{done, total, unit, phase, kept}`: `unit` is what the numbers count (`items`, `bytes`, `labels`,
`steps`) and `phase` names the step the job is in, or is `null` when it does not say; `done` and `total` count
that step only, so they start again at 0 when the phase changes. `kept` is the part of `done` an earlier attempt
finished (a job that resumed after a restart, 5.1; 0 otherwise): the ETA leaves it out and Activity says how many
were already done. `JobContext.progress(done, total, unit="items", phase=None, kept=0)` takes it. The phase is the one a worker writes in its `progress` line (the runner forwards it) or
a step of the server itself, named in `core/phases.py`: `download` (the weights, always in `bytes`), `measure`,
`write` and `suggest` (announced with a total of 0 while the size is unknown, so the row shows no percentage).
The interface words each phase with `ui.activity.phase.<phase>` and shows only the kind of the job for a phase it
does not know. The phase is stored in `queue.json` (`progress.phase`; files without it read as `null`). The
sequence of phases of a job is not part of the API (it changes with the family and with whether the weights are
cached), so the Activity panel shows no "step k of n". A job that ends `done` has no phase; a failed one keeps
the phase it failed in. The ETA is per step: a step is a phase with its unit and total, and its ETA counts from the
first report of that step (a `done` that goes back starts it again) with the rule below. Two phases that alternate
(`masks` and `matching` on every image, `train` and `validate` once per epoch) each keep their own start, so the
estimate stays steady and the time of the validations counts in the training's.

`queue.json` is written (atomically) on every state change and, while a job runs, at most once a second for
its progress. The last 200 finished jobs are kept; a damaged `queue.json` is moved to `queue.damaged.json` and
the queue starts empty.

**Restart** (`core/restart.py`). The ML jobs that only compute and write their result at the end go back to the queue on start
instead of failing: `ml_train` (a training of classification, detection or segmentation), `ml_predict`,
`ml_measure`, `learn_and_suggest` of the anomaly type, `ml_embed` queued alone and `ml_sam_encode`. Each of them
was queued with a `Resume` (the name of the function that queued it and its arguments, the device resolved),
kept in `queue.json`; the app registers those functions (`Scheduler.remakes`, `web/app.py`) and the scheduler
calls the function again when the job's turn comes: its call to `submit` fills the waiting job instead of adding
one. So the job keeps its id, and with it its run folder `runs/<job id>`, its run log and the version number it
had reserved (4.1). Every other job that was `queued` or `running` becomes `failed` with `interrupted`: an
import of uploads or of labels, an install or change of the ML environment, `ml_apply_model`, the acceptance of
*Likely* suggestions, a learning by examples (`learn_and_suggest` of the other types, queued together with its
`ml_embed`) and `ml_compare`, because they change the person's data or are quick to ask again.
An export (a project archive, a dataset, the answers, a training set, `ml_export_model`) and a project archive
import go on too, written again from the start: a stopped export takes back what it wrote, and an import checks
the archive again but finds the images it had put in the store. A folder import goes on after the files it
finished: when it stops (the app closing, or a cancel, which leaves it resumable) it keeps them by path in
`runs/<job id>/import.json` with its report, and its next attempt leaves them out, counts them as done and kept,
adds them to its report and puts the rest of the images in the same task (left open meanwhile).
When the function cannot queue the job again (an `AppError`: its version or its examples are gone) the job fails
with that code.

- **Loop guard.** A job found `running` at start goes back at most once (`MAX_RESUMES = 1`; `crashes` in
  `queue.json` counts it): a job that itself brings the app down ends `interrupted` the
  second time. A job found `queued` never ran in the last session: it keeps waiting and does not count.
- **Clean shutdown.** The running job is asked to cancel and joined (10 s). A job that can resume keeps its run
  folder (`JobContext.resumes_later`, `ml/core/resume.py`) and goes back to the queue: `resumed` counts it (the screens say the run was resumed), `crashes` does not, so it keeps its
  crash restart, and `earlier_seconds` adds up the time its attempts ran (Activity shows the sum);
  any other running job ends `cancelled`. At the next start the queued jobs that can resume keep waiting and the
  others are marked `interrupted`.
- **`finished` of an interrupted job** is the time `queue.json` was last written, never the restart: the file is
  written whole on every change and for the progress of a running job, so that is the last write of every job
  that was still running.
- **Work kept.** The run folder of a job that resumes is kept, so its worker finds the files it had written:
  a prediction skips the images whose file or line is whole (section 6) and counts them as done in its progress,
  with `kept` (Activity: "Resumed where it stopped: 24 of 72 were already done"). The cancel file of
  the first attempt is removed before the worker starts again.
- **Jobs of Data.** The map, the health check, the label check and the text search are made again from the
  start; the health check keeps the images it had measured and the text search the embeddings in the cache.
- **A phase that ended.** A `fit` that ended without a cancel leaves its answer in
  `out/phases/fit.json` of the run folder, with the stamp of its examples, version, settings and images
  (`ml/core/kept_phase.py`). A job that resumes gets it back from `run_worker` with no worker and goes on with
  the next operation (an anomaly learning answers the images with the bank it had learned); Activity shows
  the phase as kept whole. Other examples or images learn again.
- **Work in two steps.** A learning from examples and the prediction of a version of examples first queue the
  embedding of the images that have none, and that job queues the next one when it ends. Both jobs share one
  `Resume` whose `step` names the job to make again (`ml/learning/learn_resume.py`): the embedding keeps the
  images it had embedded (its cache) and queues the next job as before; a learning made again keeps the version
  number it had reserved.
- **Resume by a person.** A job queued with a `Resume` that a person cancelled, or that ended `interrupted`, is
  `resumable`: it keeps its `resume` in `queue.json` and its run folder (`JobContext.keeps_files`). The
  interface calls the cancel **Pause** and shows such a job as Paused; `pausable` in the answers of `/api/jobs`
  says beforehand whether a cancel keeps the work (a `Resume` that goes on from the middle) or the job would start
  again from the beginning, which the confirmation of Pause says. `POST /api/jobs/{id}/cancel` keeps its name.
  `POST /api/jobs/{id}/resume`, `continuous-learning jobs resume JOB`, **Resume** in Activity and in Models > Runs
  (`Scheduler.resume`) put it back in the queue with the same id, so it goes on as after a restart. They are
  refused (409 `job_not_resumable`) for any other job, and (409 `job_twin_active`) while another job does the
  same work. The folder goes when the job leaves the history (`drop_forgotten_run`) or ends otherwise.
- **Checkpoints.** A fine-tuning (`ml/workers/_checkpoint.py`, in `finetune.py`, `det_finetune.py`,
  `ins_finetune.py`, `ins_finetune_rfdetr.py` and `sem_finetune.py`) writes at the end of every epoch
  `out/checkpoint/last.pt` in its run folder, whole or not at all (a `.part` file renamed into place, only the
  last epoch kept): the weights, the optimiser, the learning rate schedule, the epoch, the batch size it may
  have halved (`_memory.Batches`), the early stop (best value, its epoch and its weights, whether the training was
  over), the states of the random generators and the fingerprint of its examples. The training made again
  reads it (`weights_only`) and goes on from the next epoch with the same total of epochs; its progress and its
  history go on too (the run log replaces an epoch logged again), and the batches of the epochs it kept
  are reported as `kept`, so Activity says how much of the training was already done. It starts at epoch 1
  when there is no checkpoint, when the file cannot be read or when the examples changed meanwhile, and the fake engine
  (NumPy only, no optimiser) never writes one. The checkpoint is removed once the weights are written; a stop
  keeps it with the run folder.
  The anomaly trainings counted in steps (EfficientAD, Dinomaly) write the same file every `SAVE_EVERY` steps
  and when they are stopped, with the state of the generator that picks their images, and go on from the
  step after it, its steps reported as `kept`; it is removed once all the steps are done.
- **Cleanup at the end** (`drop_finished_run`, a finish listener of the scheduler): every job that ended, done,
  failed or cancelled, loses its run folder unless it is `resumable`; a failed worker leaves the end of its log in
  the error of the job.
- **Cleanup at start** (`clean_interrupted`, before any job runs): every folder of `runs/` that no job going back
  to the queue or still `resumable` owns, and the version folders without a card of the other jobs (4.1). A
  version with a card is never removed; when a folder does not say which job made it and holds files, it stays.
  Then `settle_all_runs` brings the run logs of every project up to date (Runs, above).

Jobs will carry a `group` (the user action) and `label_key`, so the UI shows **one row per user action**, not
per internal job. ETA is computed by the server when a job is read (`eta_seconds`: only after 5 s and 5% of the
work of the current phase, otherwise null; the UI rounds it to the minute and may hide it if the rate varies by more than 2x).
Double-clicking "Learn" or "Save version" is idempotent by key `kind + support_fp`.

Cancel: a `queued` job is `cancelled` at once. A `running` one is asked (cooperative): it stops at its next
`cancelled()` check and ends `cancelled` with the partial result; a job that had already passed its last
check ends `done`. Until it stops, the job keeps `cancel_requested: true` (in `queue.json` and in the API), so
every screen shows it as cancelling, also after a reload; a job found with it at the next start ends
`cancelled` and does not run again. For an import the check runs before each file, the index is written before it returns, and
the project stays consistent. A worker subprocess is asked through the file `cancel` in its run folder and
checks it between steps; a worker still alive 5 s later is stopped with its whole process tree (`psutil`); worst
loss is the segment in progress.

Importing images: the route validates (project, folder), spools uploaded files to `<workspace>/tmp/upload-*`
(the request body ends with the answer), queues an `import_images` job and answers **202** with it; the spool
moves into the run folder of the job (`runs/<job id>/uploads`, with `files.json`), which goes with the job, and
the app removes leftovers of `tmp` at start. The result
holds the counts and the refused files (up to 200, with their codes), not the list of every image.

### 5.2 Device-aware defaults

| Setting | GPU | CPU |
|---|---|---|
| Backbone | DINOv2 ViT-B/14 | DINOv2 ViT-S/14 |
| SAM | 2.1 small | 2.1 tiny |
| Fine-tuning | offered | offered only with a warning |
| Embed batch | larger, by free VRAM | 16 |
| Threads | n/a | `min(logical - 2, physical)` |

The user can override the backbone and device per job in "Advanced". Changing the backbone changes the
`extractor_fp`, so existing embeddings stay valid under the old fingerprint and a reindex is a `background` job.

---

## 6. Worker protocol (JSON lines)

Launch (`ml/core/runner.py`): `<ml_python> -u ml/workers/run.py <workspace>/runs/<job_id>/spec.json`, with the run
folder (`ml/core/run_folder.py`) as working directory. `run.py` is the single entry point: it loads the worker module of the family named
in the spec (by file path, from the manifest), says `hello`, calls the operation and writes exactly one `done` or
`error` line. `spec.json` carries everything (`protocol`, `job`, `op`, `family`, `family_version`, `worker`,
`variant`, `device`, `threads`, `seed`, `params`, `inputs`, `out_dir`, `cancel_file`; no secrets: a Hugging Face
token travels only in the process environment). The server reads **stdout** (one JSON object per line, UTF-8)
on a reader thread; **stderr** goes to `worker.log` in the run folder. Stdin is not used: a thread blocked on a
stdin pipe can stall the whole worker process on Windows, so the cancel request is the file `cancel` in the run
folder (`spec.cancel_file`). Large payloads never travel in JSON: vectors and masks are files (`npy`, `png`) and
the line carries a relative path. Workers do not import the server package (it may not even be installed in
the ML Python); they use the standard library, NumPy, torch, timm and the neighbour `_protocol.py`
(`tests/rules/test_workers_isolated.py` checks it by AST).

Every line has `v` (protocol version), `type`, `ts` and `job`. `ml/workers/_protocol.py` writes them (a family
never writes lines itself: it gets a `Session` with `progress`, `log`, `warning`, `segment` and `cancelled`)
and `ml/core/protocol.py` validates each one on the server side:

| `type` | Fields | When |
|---|---|---|
| `hello` | `protocol`, `pid`, `device` (required); `python`, `threads`, `family`, `family_version`, `worker_sha256` | first line (only an `error` or a `heartbeat` may come before it); a mismatch is `worker_protocol_mismatch` |
| `log` | `message` | informative |
| `warning` | `code`, `message`, `params` | does not stop the job (`bad_image`, `batch_reduced`); the card of a training keeps the ones meant for the person (4.2) |
| `progress` | `phase`, `done`, `total` (required); `unit`, `kept` (the part of `done` an earlier attempt finished) | at most 2 per second (the last one always goes) |
| `heartbeat` | none | every `spec.heartbeat_interval` seconds (30 s), from a thread of the session, from the start of the worker until its final line |
| `segment` | `path`, `ids_path`, `count` | an embedding segment written and committed |
| `epoch` | `epoch`, `epochs`, `metrics{}` (`loss`, `val_macro_f1`, `val_accuracy`, `seconds`) | end of a training epoch; the server keeps the history in the run log of the training |
| `done` | `result{}` (with `cancelled`) | exactly one, last line |
| `error` | `code`, `params`, `message`, `fatal` | `fatal: false` is kept as a warning; a fatal one fails the job with its code when the code is registered (`device_unavailable`, `family_not_found`...), else `worker_error` |

```
{"v":1,"type":"hello","job":"j17","protocol":1,"device":"cuda:0","threads":8,"torch":"2.9.0","pid":4120,"ts":"..."}
{"v":1,"type":"setup","job":"j17","phase":"load","file":"dinov2_vitb14","done":1,"total":1,"ts":"..."}
{"v":1,"type":"progress","job":"j17","phase":"embed","done":64,"total":500,"ts":"..."}
{"v":1,"type":"segment","job":"j17","path":"seg-000007.npy","ids_path":"seg-000007.ids.json","count":64,"ts":"..."}
{"v":1,"type":"done","job":"j17","result":{"embedded":500,"skipped":0,"seconds":9.8},"ts":"..."}
```

Rules:
1. One bad image never kills the job: `warning{code: bad_image}`, listed in `done.result.skipped`.
2. Cancel: the worker checks the cancel file between batches, commits the current segment and exits with
   `done{cancelled: true}`; the job ends `cancelled`. A worker that ignores it is stopped after 5 s.
3. Watchdog: the server stops the process tree (`psutil`: terminate, wait, kill) if no line arrives in 120 s
   (`worker_timeout`). The `heartbeat` lines count, so one long step (a forward pass on a slow or shared CPU)
   is not a silence; a worker that sends only `heartbeat` lines for 1 hour is alive but stuck and is stopped
   the same way (`worker_stalled`). The session writes every line under one lock, so a heartbeat never cuts
   another line. Settings can set a time limit per job in minutes (`job_max_minutes`, 0 for none): a worker
   that runs longer is stopped the same way (`worker_time_limit`). An out-of-memory error, reported by the
   worker or in the last lines of a crash, ends the job with `worker_out_of_memory` and a plain message.
4. A line that is not valid protocol stops the worker (`worker_protocol`, with the reason).
5. The process ends without `done` or `error` = `worker_crashed` with the exit code and the last 20 stderr lines,
   any `hf_` token masked.
6. `_protocol.py` is the only shared module; `hello` carries the sha256 of the worker file.
7. The worker reports the device it actually used in `hello`; if the requested CUDA device is unavailable it
   emits `error{device_unavailable}`.

**One file per image.** It is written whole or not at all (`_common.save_npz`: a `.part` file renamed into place).
Before it writes a folder of `<image id>.npz` files, a worker calls `_common.kept_outputs`: the whole files of
the images it is asked for are kept and those images are not predicted again (they count as done in
`progress` and in `predicted`); a `.part` file, a file that cannot be read and a file of an image no longer asked
for are removed, so the server reads the folder as if it had been written in one go. The stamp of its inputs
sits beside the folder, in `<folder>.stamp` (`_common.inputs_stamp`, below): a folder written for other inputs,
or with no stamp, is emptied first. The families by example
(matching, memory, derived from boxes) and the fake ones skip this way. A detection family by example
(`det-matching-ntt`, `det-matching-owlv2`) and `fake-detect` do the same with the lines of `boxes.jsonl`
(`_common.kept_lines`): each line is flushed once written, a line cut by the stop is dropped, and the lines are
kept only when `boxes.jsonl.stamp` names the same operation, family, variant, parameters, networks and inputs,
with the content of the dataset views (`_common.inputs_stamp`): new examples or another version start over. The
checkpoint of a training is keyed by the same rule over its inputs (`_checkpoint.fingerprint`), and the kept
answer of a phase on the app side (`ml/core/kept_phase.answer_stamp`) gives the same digest except that it also
counts the lists of images asked for. A cancelled prediction writes no suggestion: its run folder keeps the lines
and files it made, so Resume goes on from them, while a new Suggest starts over. A
fine-tuned family predicts after its training, from new weights, so it writes every file again; an anomaly or
classification family writes its scores in one file at the end, so it starts again.

A **warm worker** (an `embed` or SAM process in `serve` mode that stays alive up to 5 minutes idle) is deferred
until `bench` shows that embedding 1 to 5 new images is frequent; it would be shut down before any other heavy job.

---

## 7. API sketch (all under `/api`; errors `{detail, code, params}`)

| Group | Method and route | Notes |
|---|---|---|
| Health | `GET /health` | `/health` gives `{status, version}` |
| Projects | `GET/POST /projects`, `GET/PATCH/DELETE /projects/{id}` | `GET /projects` gives `{projects, damaged: [{id, code}]}`: a damaged `project.json` or a folder without one never breaks the list. POST takes `types` (one or more; 422 `type_required` when empty; none given means classification); a project has `types` (their classes come from `GET /projects/{id}/types`). PATCH changes `name` and/or `description` in one write; DELETE moves the folder to `trash/` (204, 409 `project_busy`), or removes it for good with its caches under `?purge=true` (409 `cache_busy`); a named confirmation is a UI concern |
| Types | `GET /types`, `GET/POST /projects/{id}/types`, `GET/DELETE /projects/{id}/types/{type}`, `POST /projects/{id}/types/{type}/change` | `/types` is the catalogue `[{id}]` (every kind can be added); a type of a project is `{id, available, classes, labeled, changeable, references}` (`references`: its images kept to measure); change `{type}` answers the new type (409 `type_not_empty`, `type_exists`, `project_busy`); POST `{type}` answers 201 (422 `type_unknown`, 409 `type_exists`); DELETE answers 204, 409 `type_has_labels` (`params.count`) until `?confirm=<count>`, 409 `type_last` or `project_busy`; an unknown type is 404 `type_not_found` (3.0) |
| Classes | `GET/POST /projects/{id}/types/{type}/classes`, `PATCH/DELETE .../classes/{cid}`, `PUT .../classes/order` | stable ids, each class `{id, name, color, type}`; GET answers `{classes: [...]}`; PATCH changes `name` and/or `color` in one write; order is the full list of ids of the type (422 `invalid_class_order`); delete answers 409 `class_in_use` when it has labels. |
| Images | `POST /projects/{id}/images/import-folder` `{path, detect_masks?, confirmed?, task_name?, job_size?}`, `POST .../images/upload` (multipart `files`, form fields `detect_masks`, `paths`, the relative path of each file, used to pair masks with images, and `task_name`, `job_size`, `task`, `open`: see 3.0.1), `GET .../images?offset=&limit=&state=&class_id=&type=&task=&job=&role=&show_reference=&suggested=&level=&include_reference=&sort=&order_by=&descending=&q=` (`order_by` sorts by `added`, `name` (numbers compared as numbers), `pixels` or `bytes`, `descending=true` for the latest or largest first, ties in import order; it replaces the import, task and ids orders, but a review order of `sort` wins; `q` keeps the images whose file name contains the text, ignoring case and surrounding spaces; blank is no filter, up to 200 characters or 422, and it composes (AND) with every other filter; `task` limits to a task, `job` to one of its jobs and needs `task`; `role` is `taught`, `measure`, `in_progress` or `unlabeled` (see `role_of`) and replaces `state` and `class_id`; `class_id` is repeatable (`class_id=c001&class_id=c004`, any of them, an image with boxes of both counts once, up to 50 ids or 422, an unknown id matches nothing) and composes (AND) with `state`, `suggested`, `level`, `task` and `job`: in a `suggested` or `level` list it matches the class of the suggestion the list shows (never that of an image kept to measure), and an image to label has no class; `suggested=true` keeps the images pending review, `suggested=false` the images to label (no label and nothing to review; held back images count here unless `include_reference=true`), and `level` (repeatable: `level=likely&level=uncertain`) the unlabelled ones with a suggestion of that level, both replacing `state`, `role` and `class_id`; `include_reference=true` adds the images held back by the reference rule to `suggested` and gives them an empty suggestion, but such an image never matches `level`, goes last with `sort=review` and is in no per-level count, so its level cannot be inferred; `sort=review` (with `suggested`) orders Uncertain, Don't know, Likely; `sort=useful` (with `suggested`) follows the most useful order kept by the version whose suggestions are shown (3.6), gives each item a `reason` (`unsure`, `looks_new`, `variety` or null) and the list an `order: {ready, model}` (`ready` false without such an order: the list keeps its default), with the images kept to measure last in import order and never a reason; each item has `suggestion: {class_id, level}` or null, never a score; each item has its `task` and, when it has a reference label, `reference: {class_id, seen}` where `class_id` is null unless `show_reference=true`, so a screen that must stay blind never receives the answer), `DELETE .../images` `{ids}`, `GET /images/{iid}/file`, `GET /images/{iid}/thumb` | import answers **202** with an `import_images` job (see 5.1; the report is the job `result`); list is paginated (default 200, max 500, `state` is `all`, `labeled` or `unlabeled` and filters for real, `total` counts the matching images and each item has `label: {class_id, source, rev}` or null, `boxes` (count) and `complete`, in the annotation `type` given; for a type of boxes `status` (repeatable: `to_label`, `in_progress`, `complete`, `no_object`; 422 for another type) splits the images into four exclusive states (To label: no box, not complete, no class marked absent, and nothing to review; In progress: boxes or an absent mark, not complete; Complete: marked complete, with boxes; No object: marked complete, no box) that, with the suggestions to review, add up to the images in scope, and composes with `suggested`, `class_id`, `task` and `job`; the old `marks=complete|boxes|empty` (marked complete, with at least one box, or neither) stays one release as an alias, `classification` by default, or the first type of a project without classification); file and thumb answer only for ids a project lists, with `ETag`, `Cache-Control: immutable` and 304 |
| Labels | `GET/PUT/DELETE /projects/{id}/types/{type}/labels/{iid}` (PUT body `{class_id, rev, source?, via?}`, DELETE query `rev` and `via?` (`click` or `key`, kept in `updated.via`) and removes the class or, for boxes, every box, `complete` and `absent`; the label has `type`, `objects`, `complete` and `absent`), `PUT .../labels/{iid}/classes` (a set of classes; 422 `not_multi_label` for a project with one class per image), `PUT .../types/{type}/labels/{iid}/boxes` (`{rev, boxes: [{id?, class_id, bbox, source?}], complete, absent}`: every box of the image after an edit; 422 `box_invalid`, `box_degenerate`, `box_outside`, `absent_has_boxes`, `type_not_available` for a type without boxes), `PUT .../types/{type}/labels/{iid}/shapes` (`{rev, shapes: [{id?, class_id, kind: polygon|mask, points?, holes?, rle?, png?, source?}], complete, absent}`: every polygon and mask of the image; 422 `shape_invalid`, `shape_degenerate`, `mask_invalid`, `absent_has_shapes`, 413 `mask_too_large`, `type_not_available` for a type without shapes), `POST .../labels/{iid}/shapes/{oid}/convert` (`{rev, to: polygon|mask, tolerance?}`, tolerance from 0 to 20 pixels; without one, a tolerance by the size of each outline, see docs/models/segmentation.md), `GET .../labels/{iid}/masks/{oid}.png` (the stored mask; 422 for an object that is not a mask), `GET .../labels/{iid}/regions` (`{image_id, regions: {class_id: relative area}}`, the union per class), `POST .../types/{type}/labels/bulk` (`{image_ids, class_id}` answers `{updated, failed: [{image_id, code, params}]}`), `POST .../types/{type}/labels/move` (`{image_ids, from_class_id, class_id}`, types of objects only: the boxes, polygons and masks of `from_class_id` take `class_id`, an accepted suggestion becomes `corrected` and `class_id` stops being marked absent; answers as bulk plus `objects`, the number moved; it empties a class before it is deleted), `POST .../types/{type}/labels/promote` (`{image_ids}`, same answer as bulk plus `boxes`, the number of boxes that became examples: the references of those images become `human` labels with `via: import`, for boxes the boxes and `complete`; `no_reference` in `failed` for an image without a reference or already labelled by a person), `POST .../types/{type}/labels/reserve` (`{image_ids}` or `{percent}` from 5 to 90 (whole numbers), the same answer: the labels of those images, or that share of each class drawn at random among the labelled ones, become references with `via: measure_hand`; `not_reservable` in `failed` for an image without a label or that already has a reference), `GET .../types/{type}/labels/summary?task=&job=&include_reference=&class_id=` (`class_id` is repeatable and narrows only `suggestions` to the images labelled with, or suggested as, one of the classes, so the counts of a segment equal the total of its list; `per_class` and the rest never change) (`{type, total_images, labeled, unlabeled, per_class: {class_id: n}, reference: {total, per_class, seen, paired, agree}, damaged: [ids], boxes_per_class, complete, status (types of boxes, polygons and masks only): {to_label, in_progress, complete, no_object}, suggestions: {total, to_label, to_review, labeled, likely, uncertain, dont_know, held_back, batch_accepted, kept, check, unseen, model, orphaned}, scope}`: `scope` (null without `task`) has `{total_images, labeled, per_class, references}` of the images of the task or the job, counted like the project, so Label shows the progress of a large job without reading its images; `labeled` leaves out the images whose suggestions still wait for an answer, like `suggestions.labeled` (a box drawn there never makes the image labeled); `suggestions` and `scope` count images in the scope of `task` and `job` (the rest is of the whole project), its three buckets add up to `total` `held_back` is the images with a suggestion kept out by the reference rule and `batch_accepted` the labelled images accepted in a batch (they do not teach); `unseen` the images to label where a person rejected no suggestion, the ones *Suggest on the new images* counts; `total` and `per_class` count the images that have a reference and that no person labelled (`per_class` of a type of boxes counts the images that keep a reference box of each class), `seen` the ones that left the evaluation, `paired` those that still have a person's class and `agree` the pairs where it is the reference's), `POST .../types/{type}/suggestions/{iid}/review` (`{rev, ops: [{id, action: accept|correct|reject, class_id?, bbox?}], batch?}`: one write of a review for every type, provenance copied by the server; for boxes `bbox` (the box a person moved) is clamped to the image and rounded to 1e-6 like `PUT .../boxes`, and 422 `invalid_request` answers a box that is not finite or has nothing inside the image; 409 `suggestion_changed` carries `params.suggestion` (`class`, `level`, `model`, `run`) of the suggestion that replaced the one answered, null only for an image kept to measure; 409 `no_suggestion` (also for an accept, a correction or a reject of a "Don't know"), 422 `invalid_request`), `POST .../suggestions/{iid}/undo` (`{rev, answer?}`: `answer` (`accept`, `correct` or `reject`) names the answer to take back for a class of the whole image, so it is undone after the later writes of the image were undone; without it, the last write must be the review; 409 `nothing_to_undo`), `POST .../suggestions/{iid}/accept` (alias of one accept) and `POST .../types/{type}/suggestions/clear` (removes every pending suggestion of the type, never a label, when the version they come from no longer exists: `suggestions.orphaned` of the summary, true when images wait for review and `suggestions.model` names no version; answers `{cleared}`, the images that lost a suggestion; 409 `suggestions_not_orphaned` while that version exists). Geometry checks: `GET .../types/{type}/geometry-issues` (thresholds and `include_ignored` as query), `POST .../types/{type}/geometry-issues/ignore` and `.../unignore` (`{image_id, object_id}`, answer `{changed}`; see "Geometry checks"). | atomic write, 409 `label_conflict` carries the current label in `params.current`; later: `POST .../labels/accept` (`ids`, `scope`) |
| Pages | `GET /api/i18n/{lang}` | texts of the UI in `pt` or `en`, served from `i18n/*.json` (the shell itself is `GET /`) |
| Devices | `GET /devices?refresh=` | `{ml_python: {path, ok, python, torch, torch_error, error_code, error_params}, devices: [{id, kind, name, memory_mb, threads}], auto, lanes}`: devices best first (cuda > mps > cpu, the CPU always there), `auto` is what a job asking for `auto` gets, `lanes` the queue lanes running now; the probe of the ML Python runs at server start (in the background) or on first use, and is cached until `refresh=true`; a probe that fails still answers with the CPU and `ml_python_unavailable` |
| ML environment | `GET /envs`, `POST /envs/ml/create` `{consent}`, `POST /envs/ml/rebuild` `{consent}`, `DELETE /envs/ml` `{consent}`, `POST /ml/install` `{family, consent}`, `POST /ml/uninstall` `{extra, consent, force}` | `GET /envs` gives `{ml: {kind, python, can_install, extras: [{id, families}]}}`: `kind` is `managed`, `external` or `server`, `python` the version, `can_install` whether the app can add packages (a venv with pip), and the extras installed with the families that use each one; no paths and no sizes. `create` queues `ml_env_create`, `rebuild` `ml_env_rebuild`, `DELETE` `ml_env_delete`, `install` `ml_install_extra` and `uninstall` `ml_uninstall_extra` (section 10); `extra` is an id of the table of extras, never a package name or a path (422 otherwise); 409 `install_consent_required`, `uninstall_consent_required` (with `versions`, `current` and `projects`: what stops working), `extra_in_use` (a current version uses it and `force` is false), `ml_env_busy`, `ml_env_external`, 502 `ml_env_create_failed`, `extra_install_failed`, `extra_uninstall_failed`. `GET /families` gives `can_remove` per family |
| Families | `GET /families?functionality=` | the catalogue `{families, damaged}`; each family has its manifest fields (texts in pt and en, licence, devices, needs, operations, variants, `params` schema) plus `status` (`installed`, `needs_extra`, `not_available`, `licence_gate`), `missing`, `usable_devices` and `recommended_device`; a damaged manifest is `{id, field, reason}`; an unknown functionality is 422 `invalid_request` ([models/](models/README.md#2-family-contract)) |
| Embeddings | `POST /projects/{id}/ml/embed` `{component?, variant?, device?, size?, consent?, threshold?}` | queues `ml_embed` on the lane of the device (images not cached yet, then the groups) and answers **202**; 404 `component_not_found`, 409 `weights_consent_required` (with `bytes`, `mb`, `licence`), `component_not_installed`, `device_unavailable`, 422 `invalid_request` (size or threshold), 503 `ml_python_unavailable` |
| Embedding status | `GET /projects/{id}/ml/embeddings?component=&variant=&device=&size=` | extractor (variant, size, `extractor_fp`), `images`, `embedded`, `missing`, `bytes_on_disk` of the cache, weights (`cached`, `bytes`, `licence`, `revision`, `sha256`) and the summary of the groups |
| Caches | `GET /cache`, `POST /cache/embeddings/clear` `{project?}`, `POST /cache/weights/clear` | the size of the embeddings cache (per project: vectors and estimated bytes) and of every weights file (`used` when a version card of any project names its component and variant); the two `clear` routes delete only what can be rebuilt (the vectors of one project or of all; the weights no version uses) and answer the `bytes` freed, measured on disk; 409 `cache_busy` while a job is queued or running; labels, images, versions and projects are never touched (`ml/core/cleanup.py`) |
| Trash | `GET /trash`, `POST /trash/{id}/restore`, `DELETE /trash/{id}` | The deleted projects, the last deleted first: `{projects: [{id, project_id, name, deleted_at}]}` (no size). Restore puts the folder back under its own id (`{id, name}`; 404 `trash_copy_not_found`, 409 `project_in_list` when a project with the id is in the list again, 409 `name_taken`); an optional body `{name}` restores it under that name instead (the Trash page asks for one when the name is taken; 422 `name_empty` or `name_too_long`). DELETE removes the copy for good, then the originals, masks and thumbnails no project lists with their embeddings (204; 409 `cache_busy` while a job is queued or running). Emptying the trash is `POST /storage/trash/clear` (`ml/core/project_trash.py`) |
| Storage | `GET /storage`, `POST /storage/{kind}/clear`, `GET/PUT /storage/settings` | `GET/PUT /storage/settings` read and set `clear_weights_after_learning` (off by default, `<workspace>/settings.json`): when a learning job (a memory learning, a training or an anomaly learning) ends well and the queue is idle, the weights no version needs are cleared (`ml/core/auto_clear.py`; `Scheduler.finished.add`). A fine-tuned classification version does not count as using its pretrained file (`cleanup.keeps_own_weights`); memory, matching, anomaly and fine-tuned detection or segmentation versions still do. `GET` says which caches hold something and where their folders are, with no size: `busy`, `weights` (`used`, `unused`: files) and `caches` (`pip`, `hub`, `embeddings`, `thumbs`, `runs`, `trash`: whether each has content); `kind` is one of `weights` (the weights no version uses), `pip` (`<home>/cache/pip`), `hub` (`<home>/cache/hf` and `<home>/cache/torch`), `embeddings`, `thumbs`, `runs` (`<home>/runs`, the run folders the jobs left) and `trash` (the deleted projects, then the originals, masks and thumbnails no project lists, `ImageStore.free_orphans`), any other value is 422; the answer is `{kind}`; 409 `cache_busy` while a job is queued or running and 409 `cache_not_clearable` when a cache folder is a link or lies outside the home (`ml/core/caches.py`) |
| Groups | `GET /projects/{id}/ml/groups` | `computed`, the summary (`groups`, `largest`, `singletons`, `in_groups`, `threshold`, `extractor_fp`) and `by_image` (the group id of each image) |
| Jobs | `GET /jobs?project=&state=&kind=&limit=&offset=`, `GET /jobs/{id}`, `POST /jobs/{id}/cancel`, `DELETE /jobs/{id}`, `DELETE /jobs?project=` | newest first, `{jobs, total}` (`state` and `kind` repeat for several, `total` counts every match before `limit` and `offset`); `DELETE /jobs/{id}` takes a finished job out of the history (409 `job_active` while it waits or runs) and `DELETE /jobs` clears every finished one (`{removed}`); a job has `device` (the device lane of a heavy job, null for a light one); the UI polls every 500 ms while a job runs and every 2 s after a network failure (`shell/poll.js`); cancel gives 404 `job_not_found` or 409 `job_finished`; `GET /jobs/events?since=` does not exist and may come later |
| Tasks | `GET/POST /projects/{id}/tasks`, `GET/PATCH/DELETE /projects/{id}/tasks/{tid}`, `GET .../tasks/{tid}/jobs` | a task is `{id, name, created, job_size, open, incomplete, images, jobs, labeled, references, notes}`, `labeled` and `notes` (the open annotator notes of its images) in the annotation `?type=` (default `classification`, from the label index); `GET .../tasks` closes the open tasks that got no batch for 30 minutes and makes `Task 1` of an old project; POST is an upload that names the task (multipart `files`, `name`, `job_size`, `open`, `detect_masks`, `paths`) and answers 202 with the import job, whose `result.task` is the new task; PATCH `{name?, open?}` renames or closes (`open: true` on a closed task is 409 `task_closed`); DELETE needs `?confirm=<images>` and answers `{deleted}` (409 `task_not_empty_confirm` with `params.images`, 409 `project_busy`); `DELETE .../tasks/{tid}/jobs/{n}` does the same for the images of one job (409 `job_not_empty_confirm`); `GET .../tasks/{tid}/impact?job=` and `GET /projects/{id}/impact` answer `{images, labels, references, suggestions, busy}` for the confirmation (`busy` is the reason of a `project_busy`, or null, so the dialog refuses before asking); `GET .../jobs` gives `{task, job_size, type, jobs: [{n, first, last, images, labeled, references, notes, state}]}`; `PATCH .../tasks/{tid}/jobs/{n}` `{state}` marks a job `new`, `in_progress` or `done` (the states move up with the jobs when one is deleted); `POST .../tasks/from-images?type=` `{image_ids, name?, job_size?}` answers 201 with the new task (404 `image_not_found`); `POST .../tasks/{tid}/images?type=` `{image_ids}` moves them to the end of the task and answers it; 404 `task_not_found`, `task_job_not_found`; 422 `job_size_invalid`; 409 `task_name_taken` |
| Labelled import | `POST /projects/{id}/labeled-import/folder/preview`, `.../folder`, `.../csv/preview`, `.../csv`, for boxes `.../boxes/preview`, `.../boxes`, and for polygons and masks `GET`/`POST /projects/{id}/types/{type}/paired-masks` (the values of the paired masks; their class and `purpose` queue the job, 202, 422 `invalid_request` for a value given twice) | class folders (any level) and CSV, into the annotation `type` of the body (default `classification`) and a new task (`task_name`, `job_size`); the apply takes `purpose` (`teach_some` by default, `measure_all`, `teach_all`), `per_class` (default 10) and `seed`; the preview is a dry run, the apply queues an `import_images` job with `labels` in its result (3.2.1) |
| Export | `POST /projects/{id}/export` `{folder, scope, ids?, layout, masks, format?, type?, task?}` | job `export_dataset` to a new or empty folder; class folders or CSV, with `labels.csv` and `manifest.json` (3.2.1); for a type of boxes `format` is `coco`, `yolo`, `cvat` or `voc`; mask PNG comes later |
| Train | `POST /projects/{id}/types/{type}/train` `{family?, variant?, device?, params?, consent?}` | queues `ml_train` on the lane of the device (a fine-tuning family, `cls-finetune-timm` by default; for a type of boxes a detection family, whose version answers with boxes and is measured on the reference boxes: [models/detection.md](models/detection.md#training-versions-and-suggestions)) and answers **202**; 409 `not_enough_examples`, `weights_consent_required`, 422 `family_not_trainable`, `family_params_invalid` ([models/classification.md](models/classification.md#the-family-cls-finetune-timm-available)) |
| Runs | `GET /projects/{id}/types/{type}/runs` | the trainings, newest first: family, variant, device, parameters, split, `state` (`running`, `done`, `cancelled`, `failed`), `history` (one row per epoch, updated while it runs) and the version made |
| Versions | `GET .../types/{type}/models` (cards, newest first, and `current`, the version a person made current or null), `GET .../models/{n}`, `GET .../models/current`, `POST .../models/{n}/current` | make current is manual: it records the choice and queues `ml_apply_model`, which writes the answers the version kept as suggestions; 404 `model_not_found`. `GET .../models/{n}/impact` and `DELETE .../models/{n}` delete a version that is not current (409 `model_is_current`, `model_in_use`); the delete also removes the suggestions of that version still waiting on the images (classes, boxes, masks and regions; `suggestions` counts the images: in the impact only the unlabelled ones, whose suggestion still waits for an answer; in the delete every image that lost one), never a label nor the suggestions of another version. In the live loop, once the newest version is deleted the suggestions come from no version (`model` null) until a new one is made |
| Auto-learn | `GET`/`PUT .../types/{type}/auto-learn` `{enabled, every}` | the setting that makes a type learn again on its own after `every` new examples (5 to 1000, 20 by default; off by default), kept in `models/auto_learn.json` per type; 422 `invalid_request` out of range, 422 `type_not_available` for a type that is none of classes of images, boxes, polygons and masks. Saving it never touches a label; when it is on, the server looks at the type right after saving (so the number already reached starts a learning at once) and after each label of a person (`PUT`/`DELETE` label, `PUT` boxes, bulk label, review, undo, accept) and queues a light `learn_and_suggest` (for boxes, polygons and masks, the `ml_train` of the family, variant and parameters of the newest version, counting new Complete or No object images, at least 10) with `params.origin` `auto` when every condition of `ml/learning/auto_learn.py` holds (a version a person made current pauses it, `pinned`, only while a newer version exists; when the current version is the newest, it goes on and the new version waits in Versions for a person to make it current). The state is `state.auto` of `GET .../models` (`off`, `counting`, `below_min`, `no_version`, `queued`, `running`, `pinned`, `not_embedded`, `no_weights`, `error`) |
| Predict | `POST .../types/{type}/predict` `{model?, device?}` | the current version (while none is current, the newest one, which writes the suggestions of the live loop; it does not become current) answers again for every image nobody labelled (`ml_predict`): a fine-tuned one, or one of boxes or shapes, answers them all; one of examples (its head) or of anomaly (its bank, threshold and levels) only those it has not answered, and makes no new version; 409 `model_not_current` (another version is current), `no_current_version` (none is and the version asked is not the newest), `no_version_yet` (the type has none), `model_not_predictable` |
| Compare | `GET .../types/{type}/models/compare?a=&b=` | paired group bootstrap of the primary metric (macro-F1, mAP50 for boxes, or the image AUROC for anomaly, with `sides`: the Normal and defect images and groups, at least 10 each) on the reference images both answered: `verdict` (`better`, `no_clear_difference`, `worse`, `not_enough_data`), the difference with its interval, `n` and `groups` ([models/evaluation.md](models/evaluation.md#24-comparing-two-versions)); for boxes, from the cache of the pair or the light job `ml_compare` (202 with the job past 2 s); 409 `models_not_comparable` |
| Likely coverage | `GET .../types/{type}/models/{n}/coverage?target=` | classification and anomaly, from the answers (`answers.json`) or the image scores (`reference_scores.json`) a version kept on the images kept to measure, no model runs (`ml/measure/coverage.py`, `coverage_read.py`): `curve` (per candidate level, highest first: `level`, `n` answered Likely, `coverage`, and when `n` is at least 10 the `accuracy` with its group-bootstrap interval, Wilson when the draws never vary), `current` (the level of the version), and with `target` in (0, 1] the lowest level whose interval lower bound reaches it (`reachable` false when none does, or when its Likely answers counted apart with the level the other images give, `target.apart` (`ml/measure/crossfit.py`), are fewer than 10: `reason` `unreachable_apart`); `not_enough_data` below the floor of the measure (10 per class, or per side for anomaly) with no curve; 404 `model_not_found`; 409 `coverage_not_available` |
| Likely level chosen | `PUT .../types/{type}/models/{n}/likely-level` `{level, target}`, `DELETE` the same | keeps a level of the coverage curve with enough answers as a setting of the version (`ml/measure/likely_choice.py`, `models/m<n>/likely_level.json`), read with the card as `likely_choice` (`level`, `target`, `n`, `coverage`, `accuracy`, `measured`, `chosen_at`; `target` is the share asked for or, without one, the low end of the interval of the level); Train and Label review show it; it writes nothing else, queues no job and never makes a version current. The next classification or anomaly version turns the target chosen last into its own level on its images kept to measure before its suggestions are written (`ml/measure/likely_target.py`) and keeps what it used in its card as `likely_level` (`source` `target` or `own`, `target`, `from_model`, `reason` `unreachable`, `unreachable_apart` or `not_enough_data`, `level`, `own`; with `source` `target` also `cross_fitted`: `n`, `coverage`, `right` and `accuracy` counted with the level the target gives on the other images, `ml/measure/crossfit.py`; when those give fewer than 10 Likely answers the target is not used, `reason` `unreachable_apart` with `measured` and `cross_fitted`); `DELETE` goes back to the level of the version (`cleared`); 404 `model_not_found`; 409 `coverage_not_available` with `reason` `not_enough_data` or `level` (not a level of the curve) |
| Anomaly threshold by a goal | `GET .../types/anomaly/models/{n}/threshold?goal=defects&target=0.9` (`goal` `defects` or `false_alarms`), `PUT` the same path `{goal, target}`, `DELETE` the same | reads the scores the version kept on its images kept to measure (`ml/anomaly/threshold_choice.py`): `status` (`measured` or `not_enough_data` below 10 images a side), `n`, `normal`, `abnormal`, `floor`, `similar_to_example`, `current` (the threshold of the version with `defects_found` and `normal_flagged`, each a share with its 95% Wilson interval) and, with a goal, `preview` (the highest threshold that meets it, with the same shares); nothing runs. `PUT` keeps the goal with the version (`models/m<n>/threshold.json`, read with the card as `threshold_choice`), never makes a version current; the next anomaly version turns the goal chosen last into its own threshold on its images kept to measure and keeps `threshold_level` (`source` `target` or `own`, `goal`, `target`, `model`, `reason`), and with `source` `target` its `measure.at_threshold` is cross-fitted (`counted` `cross_fitted`, `folds`: each image counted with the threshold the goal gives on the other images); `DELETE` forgets it (`cleared`); 404 `model_not_found`; 409 `coverage_not_available` (`reason` `type`, `answers_not_kept` or `not_enough_data`) |
| Metrics by group | `GET .../types/{type}/models/{n}/groups?by=tag\|batch\|size` | the measure of one version split by tag (with a group, `group` null, for the images without a tag), import batch (named by its folder, never its path) or, for boxes and separate objects (masks), object size (`small`, `medium`, `large` by the share of the image the object covers; the cut-offs are in `sizes`), from what the version kept (no model runs; for boxes, the boxes its measure scored, `measure_boxes.json`, so a group of every measured image gives the mAP50 of Measure): per group `n`, `images`, `status` and, at or above the floor, the metric of the type (`macro_f1`, `map50`, `mask_map50`, `auroc` for anomaly from its kept image scores, `ml/measure/by_group_anomaly.py`; a group of defect images only is ranked against every Normal image kept to measure, `vs_normal`; a group of Normal images only has no number, `one_side`) with its group-bootstrap interval, and `much_worse` when its interval lies below the one of the rest (then `rest`, and `errors` with `error_ids`, the first 500 images of the group the version got wrong, for the Data link); `measured` is the number of images kept to measure the version was measured on (`ml/measure/by_group.py`); 409 `groups_not_available` (no answers kept, `measure_not_kept` for boxes measured before their scored boxes were kept, size for classification or anomaly, regions) |
| Compare by group | `GET .../types/{type}/models/compare/groups?a=&b=&by=tag\|batch\|size` | two versions measured by the groups of Metrics by group on the same images, the images kept to measure both answered (scored, for anomaly), with the images near an example of either left out (`similar_to_example`): per group `n`, `images`, `status` and, when both have a number, `a` and `b` (the metric with its group-bootstrap interval) kept for reading, with the paired difference B - A of the verdict of Compare (`difference`, `{value, low, high}`: same bootstrap and seed; for classification the discordant floor, `blocked` and `discordant`) and `change`: `better` or `worse` when its interval lies above or below 0, else `no_clear_difference` (`ml/measure/by_group_compare.py`); `measured` counts the images both answered; 404 `model_not_found`; 409 `groups_not_available` as for one version |
| Model export | `POST .../types/{type}/models/{n}/export` `{folder, confirmed?}` | job `ml_export_model` (cpu lane): `model.onnx` and `model.json` to a new or empty folder; 409 `export_not_installed` without the `onnx` package in the ML Python; the job fails with `export_check_failed` (nothing written) when ONNX Runtime finds the file answers unlike the model; `model.json` carries `sha256`, `bytes` and `app_version` |

### 7.1 Command line (`cli_api/`)

The commands drive the API from the terminal; none has code of its own for what a route already does, each asks
the route.

| Command | Route it asks |
|---|---|
| `projects list`, `projects create NAME [--type T]...`, `projects delete ID` | `GET/POST /projects`, `DELETE /projects/{id}` |
| `import images\|labeled\|csv\|boxes\|shapes --project ID PATH` | `POST .../images/import-folder`; for `labeled`, `csv` (`--file-column`, `--class-column`, `--delimiter`, `--strip-prefix`), `boxes` and `shapes` (`--format` required, type `segmentation` by default) first the `preview` of `.../labeled-import/folder`, `.../boxes` or `.../shapes`, then the apply with the mapping the preview proposes for each name (a label that differs is kept, or replaced with `--on-conflict replace`) |
| `archive export --project ID FOLDER [--images] [--weights]`, `archive import FILE` | `POST /projects/{id}/archive` (a `.zip` named after the project in an existing folder outside the data folder), `POST /archives/import` (always a new project) |
| `learn --project ID [--type T] [--family F] [--variant V] [--epochs N] [--download] [--again]` | `POST .../types/{type}/learn` (adds a version, never makes one current), or `POST .../types/{type}/train` for detection and segmentation (the server picks the family that matches by example and the variant of the device unless `--family` or `--variant` says) and for a fine-tuning family of classification; `--family` and `--variant` apply to every type, and a family that is not one of the type (`GET /api/families?functionality=`) stops with `family_not_of_type` and the list of its families; `--download` is the `consent` to download weights; `--epochs` is the `epochs` parameter of a training and is refused for a round that only learns; `--again` is the `again` of a round that learns from the examples (a training always runs, so it is not sent) |
| `families [--type T]` | `GET /api/families[?functionality=T]` (id, type and approach of each family; the ids of `learn --family`) |
| `measure --project ID --model N [--type T]` | `POST .../types/{type}/models/{n}/measure` (detection and segmentation) |
| `versions --project ID [--type T]` | `GET .../types/{type}/models` (newest first; the version that writes the suggestions marked `current`, or `current (newest, not pinned)` while none was made current) |
| `versions --project ID [--type T] --current N` | `POST .../types/{type}/models/{n}/current` (follows the job that writes its suggestions) |
| `suggest --project ID [--type T]` | `POST .../types/{type}/predict` (the current version, else the newest, on the images nobody labeled; no new version) |
| `notes --project ID [--type T] [--state open\|resolved\|all] [--task N [--job N]]` | `GET .../types/{type}/notes` (open ones by default) |
| `runs --project ID [--type T]`, `runs ... --delete JOB`, `runs ... --delete-stopped` | `GET .../types/{type}/runs`, `DELETE .../runs/{job}`, `DELETE .../runs/stopped` (a cancelled or failed run with what it owns) |
| `jobs list [--project ID] [--state S]... [--kind K]... [--limit N]`, `jobs pause JOB` (keeps the run), `jobs cancel JOB` (stops it and, for a learning, deletes its run as Cancel does in the app), `jobs resume JOB [--no-wait]`, `jobs wait JOB`, `jobs clear [--project ID]` | `GET /jobs`, `POST /jobs/{id}/cancel`, `POST /jobs/{id}/resume`, `GET /jobs/{id}` until it ends, `DELETE /jobs` |
| `trash list`, `trash restore ID [--name NAME]`, `trash purge ID\|--all` | `GET /trash`, `POST /trash/{id}/restore`, `DELETE /trash/{id}`, `POST /storage/trash/clear` |
| `export --project ID FOLDER [--scope] [--layout] [--format] [--output] [--reference] [--task N]` | `POST /projects/{id}/export` (a new or empty folder; nothing is overwritten; `--task` keeps the images of one task) |
| `export --project ID FOLDER --training-set [--type T] [--format] [--output]` | `POST /projects/{id}/export/training-set` (train, val and test with the default split) |
| `export --project ID FOLDER --results [--type T] [--task N] [--tag TAG] [--run-on IMAGES]` | `POST /projects/{id}/export/results` (the answers; `--run-on` first imports IMAGES into a new task and answers it with `.../predict`, or a learn round for a version of the memory family and for anomaly, whose new version writes the answers for the export while the current version stays current) |
| `export --project ID FOLDER --model N [--type T]` | `POST .../types/{type}/models/{n}/export` (ONNX; the type defaults to the first of the project) |

Without `--type`, `versions`, `suggest`, `learn` and `notes` use the only annotation type of the project, or
classification when it has several and one of them is classification (else they ask for `--type`); `export` and
`measure` use the first type and the one type of boxes or shapes.

A command that queues a job follows it (`cli_api/jobs.py`): it polls `GET /jobs/{id}` and writes each change of the
progress to stderr (`kind state phase done/total unit`), follows `next_job` (the embedding before a learning), and
prints the job that ended; `--no-wait` prints the queued job and stops. A job that fails or is cancelled exits with
1 and its `error_code`. `jobs list --state` takes the words the list prints (`waiting`, `running`, `done`, `failed`,
`canceled`, `paused`, `interrupted`: a failed job the app stopped that Resume can go on with). `jobs clear` only drops finished jobs from the history (paused and interrupted ones stay, with what they kept); `runs --delete` deletes the working files of a paused, canceled
or failed learning, and `trash purge` the projects already deleted to the trash.

- **Transport** (`cli_api/transport.py`): if a server answers `GET /api/health` on the port (default 8095,
  `--port` or `CONTINUOUS_LEARNING_PORT`), the command is its client over HTTP on the loopback address. If none
  does, the same app (`create_app`) starts inside the command through ASGI, with no socket, and stops at the end;
  its lifespan opens the workspace, so only one instance holds it, as with `serve` (a command that finds the
  workspace in use says so and exits with 1). The routes, the errors and the language (`Accept-Language`) are the
  ones of the interface. Such a command starts only the jobs it queues or resumes: the jobs already waiting in
  `queue.json` stay there for the server, so `jobs wait` on one of them says it waits for the app and exits with 1
  instead of waiting forever. `--home` points the command at another data folder, as `CONTINUOUS_LEARNING_HOME`
  does for the server. The web app is read only when a command has to run it (`build_app`, through
  `importlib`), so `--help`, `--version` and the commands that ask a running server start without it.
- **Paths**: a folder or file typed for an import, an export, an archive or a new folder is refused with
  `path_inside_workspace` (422) when it is the data folder or inside it. The check (`system_folders.is_inside`)
  does not trust the spelling: the `\\?\` and `\\.\` prefixes are taken off, an administrative share of the
  same machine (`\\localhost\C$`) is read as its drive, and a path whose folder above it is the same folder on
  disk (a junction, a short name) is inside too. The rows of a CSV written by someone else are held to the
  same check and to the share of the CSV: a row inside the data folder or on another network share is not
  read and is reported as not found.
- **Runner** (`cli_api/runner.py`): the options every command takes (`--json`, `--port`, `--home`), the output and the exit
  code. `--json` prints the answer of the API as it is; without it the command prints short lines.
- **Exit codes**: 0 it worked; 1 the API or the settings refused (the text goes to stderr; with `--json` stderr holds
  `{"error": {"code", "detail", "params"}}`); 2 a wrong option.

ES modules without a build step: `main.js` loads the shell and the Projects page, and reads every other page with
`import()` the first time its address opens; a page builds its screen from the `components/` it needs, and both use
the shared modules of `shell/` (`api.js` is the only place that talks to the server).

```
js/main.js
js/first-paint.js  (classic script in <head>: applies the saved theme, sidebar and language before the first paint)
js/shell/        the frame and what every screen shares: api, store, i18n, theme, toast, dialog, hotkeys, routes, topbar, sidebar, poll, progress, upload, measure, format, dom, icons and the like
js/components/   one module per widget or dialog of a screen: the label screen and its canvas, box and mask editors, the data library, import and export dialogs, the model picker, train, learn and evaluate panels, the learning curve, version lists
js/pages/        projects.js project.js data.js label.js models.js evaluate.js
templates/       base.html index.html _icons.html (line icons as a Jinja macro: no icon font, no CDN)
static/css/      tokens.css (colour tokens, light/dark by data-theme and prefers-color-scheme) and app.css, shell.css, projects.css, data.css, label.css with label-panel.css, label-responsive.css, label-learn.css, label-side.css and label-shapes.css (one sheet in six files, loaded in that order), draw.css, models.css, overlays.css
i18n/pt.json en.json   (in the package root, not under web/)
```

- Pure `export function` modules testable in jsdom; I/O isolated in `shell/api.js`.
- **Wide layout**: `.page` has no `max-width`; fluid CSS grid (`repeat(auto-fill, minmax(...))`); the annotation
  tool is canvas in the centre plus collapsible side panels; prose only is capped at 72ch.
- **Areas and colours**: Projects (indigo), Data (teal), Label (violet), Learn (amber), Review (magenta),
  Evolve (green); the active area sets `--area` on `<body data-area>`. Semantic colours (ok, warn, danger) are fixed.
- **Themes**: tokens use `light-dark()` with `color-scheme`; the manual selector sets
  `:root[data-theme="light"] { color-scheme: light }` and `[data-theme="dark"] { color-scheme: dark }`;
  `settings.theme = auto | light | dark`. Full token list in [UX.md](UX.md).
- **Serving**: `web/pages.py` serves `/` (the shell, written in the language of the request) and
  `GET /api/i18n/{lang}`; `web/static` is mounted at `/static`. The texts come from the route, not from copies
  under `static/`, so `i18n/*.json` is the only source and the wheel carries one copy. File types for `.js` and
  `.css` are fixed in code because a Windows registry can map `.js` to `text/plain`, which browsers refuse for
  modules. Everything is served locally: no CDN, no web fonts (system font stack).
- **Caching**: the page names the build of the static files (`static_build()`, a digest of their names, sizes and
  times). It loads `main.js` from `/static/v/<build>/js/`, so every module it imports by a relative address comes
  from the same build, and the stylesheets with `?v=<build>`; both are served with a one-year immutable cache, so a
  reload asks for none of them and any change of a file changes every address. `/` and the plain `/static/...`
  addresses are `no-cache`.
- **i18n**: flat keys `area.name`, plural keys `x.one` / `x.other` (`Intl.PluralRules`); a text with more than one
  count chooses its words inline, `{done} of {total} {total:image|images}`; numbers and dates via `Intl`, pt-BR and en pure, technical terms kept in English in pt (dataset, embedding, batch, epoch, frame, grid,
  checkpoint, few-shot, fine-tuning). Key and placeholder parity tested; one glossary tested.
- **Scripts** (native ES modules, no build): `main.js` is only the router (it reads the address with `shell/routes.js`: `#/projects`, `#/settings` and `#/p/<id>/<section>`, and rewrites the first addresses of the application); `shell/` has the services (`api`, `i18n`, `dialog`, `toast`, `store`, `theme`, `hotkeys`, `dom`, `icons`, `format`, `current-project`) and the shell (`sidebar`, `topbar`, `activity`, `routes`), `components/` one module per component (menu, popover, class chip, colour dialog, project dialogs, project card, class row and panel) and `pages/` one per screen (`projects`, `project`). The markup of a screen is a `<template>` in `index.html`; scripts build the parts that depend on data with `shell/dom.js` (text is always set as text, never parsed as HTML). An API error code is translated as `error.<code>` and written next to the field that caused it.
- **Label**: `pages/label.js` opens `components/label/label-screen.js` (a state object `s` shared by the functions of `label-init`, `label-wire`, `label-paint`, `label-review`, `label-nav` and `label-answer`) for a type whose label is the class of the image
  and `components/boxes/box-screen.js` for a type of boxes. The box screen (`components/boxes/`) is `box-screen.js` plus
  modules of functions over one state object (`box-state.js`, `box-open.js`, `box-build.js`, `box-hooks.js`,
  `box-paint.js`, `box-strip.js`, `box-marks.js`, `box-answers.js`, `box-data.js`, `box-nav.js`, `box-shortcuts.js`). It keeps the same workspace (queue, rail, canvas,
  tabs) and adds `boxes/box-editor.js` (draws the boxes in the `labels` layer of the canvas and handles pointer and
  keyboard editing; a state object `s` that the functions of `box-editor-state.js`, `box-editor-view.js`,
  `box-editor-api.js` and `box-editor-pointer.js` share, the pure geometry in `box-geometry.js`), `box-review.js` (the
  review of suggested boxes in the `suggestions` layer, the same way: `box-review-state.js`, `box-review-view.js`,
  `box-review-answers.js`, `box-review-drag.js` and `box-review-api.js`; selecting, answering, Accept all, Retry
  and Undo, the outline of a suggestion and the ends of the slider of the threshold are shared with the review of masks in
  `components/review/`, and `box-review-answers.js` and `shapes/review-actions.js` only give the adapter of their
  shape in `s.shape`), `boxes-dialog.js` (the import dialogs for
  boxes, polygons and masks, with `boxes-dialog-parts.js`, `boxes-dialog-source.js` and `boxes-dialog-preview.js`),
  `box-session.js` (one state per image, undo and redo, a debounced `PUT .../boxes` with the
  `rev`, one write at a time per image, 409 handed to the page) and `shape-list.js` (the Shapes tab). A
  segmentation type opens the same box screen with `shapes/polygon-editor.js` in place of `boxes/box-editor.js` (the same
  interface, plus drawing, holes and vertices; the editor is a state object `s` that the functions of
  `polygon-state.js`, `polygon-dom.js`, `polygon-view.js`, `polygon-edit.js`, `polygon-pointer.js` and `polygon-api.js`
  share, with the methods for masks in `mask-api.js`; pure geometry in `polygon-geometry.js`), the session in shapes mode
  (`PUT .../shapes`, a mask sent without its pixels keeps its file) and the words of `shape-words.js` ("shape"
  where boxes say "box"). The brush and the eraser live in the same editor: `shapes/mask-brush.js` (strokes, the ring,
  the keyboard pen, the option strip; its parts are the `brush-*.js` modules around one state object), `shapes/mask-layer.js` (the masks drawn on a canvas under the SVG, the stored PNGs
  read into bits, the PNG of a save) and the pure `shapes/mask-pixels.js` (bits on a working grid of at most 4096 × 4096,
  stamping, hole and outline fills, the full-size PNG pixels). Click-to-segment (`shapes/mask-sam.js`, parts `sam-*.js`) and the review of mask suggestions (`shapes/mask-review.js`, parts `review-*.js`) are split the same way. The session asks the editor for the PNG of each mask
  whose pixels changed since the last save and waits 800 ms after the last stroke.
- **Data**: `pages/data.js` opens `components/data-library.js`, which is only the order in which the page is built. The
  page is one state object (`components/data/data-state.js`: the filter, the scope, the tab, the ids, the name search
  and the widgets) that the module-level functions of `components/data/` read and write: `data-build.js` makes the
  widgets, `data-paint.js` writes the count, the tabs and the selection bar, `data-scope.js` the scope and the tab,
  `data-review.js` the review filter and the Learn panel, `data-import.js` the imports and their report,
  `data-menus.js` the Import and Export menus, `data-selection.js` the selection bar and the viewer,
  `data-controls.js` the thumbnail size, the tabs and the language change, `data-drop.js` the drag and drop of
  files and `data-open.js` what runs when the page opens.
- **Hotkeys**: captured only in `shell/hotkeys.js`, by `event.code` (works on ABNT2 and other layouts), disabled
  while a text field has focus, one-key shortcuts can be turned off or remapped (`settings.hotkeys`).
- **Responsive**: breakpoints below 480, 480 to 767, 768 to 1023, 1024 to 1439, 1440 to 1919, 1920 and up; touch
  targets 44 px on coarse pointers; no horizontal page scroll at 320 px.
- Dialogs always have a visible Close button, Esc, focus trap and focus return.

---

## 9. Performance and RAM budget

`continuous-learning bench [--device auto|cpu|cuda:0] [--n 200] [--component dinov2-s] [--images FOLDER]
[--download]` runs the `embed` worker of a backbone on `n` images (the first images of a folder, masks next to
them left out, or generated noise images) and prints images per second (the embedding loop: decode, preprocess,
network; loading the network is reported apart) and the peak resident memory of the worker process tree
(sampled every 0.1 s). The result goes to `<workspace>/bench.json`. `--family det-matching-ntt` measures a
detection family instead (20 images by default): its worker runs `predict` with the networks of the default
variant for the device, without the region cache and against references with no exemplar, so the figure is
the cost of the regions of a new image (SAM 2.1 automatic masks and DINOv2 tokens pooled per mask); it is
recorded under `<family>:<variant>:<device>`. `--family int-sam21` (or `int-mobilesam`, `int-samhq`) measures click-to-segment: the SAM 2.1 or MobileSAM
encoder per image (the time the annotation view announces while an image is prepared), the decoder per click
(five random clicks per image) and, when the images have one mask next to them, the clicks a simulated person
needs to reach IoU 0.9 (each click on the middle of the largest error).

### 9.1 Throughput

The cost of an embedding grows with the parameters of the network and with the square of the input side, so a
larger network or a larger input is slower; the real figures come from `continuous-learning bench`, never from
this page. On a GPU the bottleneck becomes JPEG decode: `Image.draft()` (part of the fingerprint) and two decode
threads overlapped with the forward pass keep it busy. Fine-tuning a ViT fully costs more than a forward pass, so
a large ViT is fine-tuned only on its last layers or with LoRA, and dense and detector fine-tuning is
recommended on a GPU only.

### 9.2 Memory rules

Rules: one heavy job per device, so the peak is the server plus one worker per active device; a RAM guard in the
worker (`psutil` each batch) emits `error{oom_guard}`, saves the checkpoint and exits when the resident memory
exceeds the limit or free memory runs low; the runner refuses to start when the estimate of a job exceeds a share
of the free RAM (VRAM on a GPU); `DataLoader num_workers` stays small; dense suggestions stream one image at a
time. The server does no heavy work and imports no torch; embeddings are read with `mmap`.

### 9.3 Responsiveness

- The server does nothing heavy: only small NumPy (fit, ranking) in `light` threads, BLAS limited to 4 threads.
- CPU worker: `torch.set_num_threads(min(logical - 2, physical))`, below-normal priority on Windows, so the browser
  and server keep 2 CPUs.
- Browser: the grid uses thumbnails and `loading="lazy"`; the full image only in the annotation view with prefetch
  of the neighbours; lists are paginated; queue polling with `since` or `ETag`.
- A label is written, the live head updated and the suggestions listed without waiting for a worker; the e2e
  tests watch this loosely in CI and strictly in a manual `perf` run.

### 9.4 Disk

| Item | Size |
|---|---|
| Embeddings fp32 | `n x d x 4 B` |
| Patches fp16 (opt-in) | `n x (size/14)^2 x d x 2 B`, opt-in with a ceiling |
| Thumbnails | one small file per image |
| Weights | opt-in cache, one folder per variant |
| `examples` version | `head.npz`: `W`, `b`, `lam`, projection seed |
| Fine-tuned version | one checkpoint; `current`, `parent` and best keep `weights/` |
| SAM embeddings | one per image (fp16), disposable cache |

`disk_budget_gb` (default 10) per workspace. Before a heavy job, free space must be at least 2x the job's
estimate plus a 2 GB reserve. `gc` removes in this order: patches, SAM, thumbs, unused embedding segments, originals no project lists,
unreferenced weights, checkpoints of non-current versions. Cards, `support.json` and `eval.json` are **never**
removed by `gc`.

### 9.5 Failure recovery

- Crash of a worker: `worker_crashed` + log; the job fails with that code and is not re-queued. A fine-tuning
  that was running when the app closed or stopped resumes from its last epoch (5.1).
- Power loss or server crash: everything is written atomically; one JSON per label bounds damage to one image; on
  open: take over an orphan lock; remove tmp files and incomplete segments; re-queue once the ML jobs that can
  resume, mark the others `interrupted` and remove what they left (5.1); stop
  orphan workers by checking the **command line** before killing (never by PID alone); a corrupt JSON raises
  `DamagedFile` with recovery instructions.
- Disk full: `ENOSPC` becomes `disk_full`, the job stops cleanly, tmp is removed.
- Several tabs: `rev` + 409; the queue is the single source of truth for jobs.
- A workspace inside a sync folder (OneDrive and similar) gets a warning; placeholder files get a timeout and a
  message instead of freezing the UI.

---

## 10. Install and extras

| Layer | Contents |
|---|---|
| **Core** `pip install continuous-learning` | fastapi, uvicorn, jinja2, python-multipart, pydantic, numpy, pillow, keyring, psutil. No torch, no scikit-learn, no opencv. Head, k-means, margin, bootstrap, McNemar (`math.comb`), KS-free drift rule, metrics are NumPy |
| `[ml]` | torch, timm |
| `[sam]` | torch, hydra-core, iopath and the SAM 2.1 runtime pinned to a commit (`sam2`, from GitHub, so it needs git); the family Detection by example and the SAM components need it |
| `[onnx]` | onnxruntime |
| `[dev]` | pytest, pytest-cov, httpx, mypy, ruff, pre-commit. |

- **ML Python**: the interpreter that runs the workers. The order is `CONTINUOUS_LEARNING_ML_PYTHON` (an
  external environment), then the environment the app manages (`<home>/envs/ml/`) when it exists, then the
  Python of the server, so `pip install "continuous-learning[ml]"` in the same environment is enough.
  `ml/workers/probe.py` runs in that Python (the
  server never imports torch) and reports its version, torch, the devices (each CUDA device with name and
  memory, MPS, the CPU threads) and the installed version of each module the families `require`; the answer is
  cached until `GET /api/devices?refresh=true`. A family whose modules are missing shows `needs_extra` with the
  extra to install. The app installs it only when the person asks and agrees (`POST /api/ml/install` with
  `consent: true`, `ml/catalog/install.py`). The requirements of each extra are one table in the package
  (`ml/catalog/extras.py`, versions pinned), and a test keeps it equal to the extras of `pyproject.toml`; so the install
  works when the app runs from a source tree or was installed before the extra existed. The `ml_install_extra` job
  runs on the `cpu` lane and calls `pip install` of the ML Python with those requirements, with its own cache
  folder under the home of the app (`cache/pip`), without the `PIP_*` variables of the environment and with
  `--no-input`, then runs the probe again, so the family can be chosen without restarting. The probe also runs
  again after a cancel or a failure. A cancel works even when pip prints nothing and stops pip and the processes
  it started (a `git` clone included, on every system); a job that runs longer than an hour stops. The request is
  refused with `ml_env_busy` (409) while any ML job is waiting or running in any lane, and the check and the
  submit are one atomic step (`Scheduler.submit_exclusive`), which also returns the job already queued for the
  same extra. Progress counts the packages pip collects; a failure is `extra_install_failed` with a fixed reason
  and no path or pip output (they go to the log). `GET /api/families` gives `can_install` (the extra is in the
  table); when the ML Python does not answer, the request is `ml_python_unavailable`. The screen and the errors
  never show a command to run: without an environment the app can install into, they say that installing from
  the interface is not available in this setup and point to the install guide (README).
- On Linux the default torch wheel pulls CUDA (GBs): the README documents the CUDA install for GPU machines and
  `--extra-index-url https://download.pytorch.org/whl/cpu` for CPU-only ones; on Windows PyPI already ships the
  CPU wheel. CI uses the CPU index.
- **Managed ML environment** (`ml/envs/envs.py`): `POST /api/envs/ml/create` with `consent: true` queues
  `ml_env_create` on the `cpu` lane (one at a time, `ml_env_busy` like the install). The job runs
  `python -m venv <home>/envs/ml` with the Python of the server and without the `PIP_*`, `PYTHONPATH`,
  `PYTHONHOME` and `VIRTUAL_ENV` variables, checks that the venv has pip, writes `state.json`
  (`{extras, torch_index}`) and makes it the ML Python, with the probe run again, so no restart is needed. An
  environment that already exists is kept. The torch index comes from the probe of the Python in use at that
  moment: a CUDA device gives `cu126` (the CUDA index of PyTorch), Linux without a GPU `cpu` (the CPU index), and
  Windows without a GPU and macOS `pypi`. A Python without torch cannot see a GPU, so then `nvidia-smi -L` is
  asked and a GPU it lists chooses `cu126` too; when the probe failed or nothing found a GPU the CPU choice is
  taken. In the
  managed environment the install passes that index to pip (`--extra-index-url`) and records the extra in
  `state.json`. Any other ML Python must be a venv with pip, else the install is `ml_env_external` (409); an
  external environment is never changed by anything but an install the person asks for, and the app never
  removes packages from it. `POST /api/envs/ml/create` is also `ml_env_external` when
  `CONTINUOUS_LEARNING_ML_PYTHON` is set, since the managed environment would not be used. A failure is
  `ml_env_create_failed` with no path or output (they go to the log). In the family card, when the ML Python is
  the server's and cannot receive packages, Install makes the environment first and then installs, under one
  consent that says so.
- **Removing an extra** (`ml/catalog/uninstall.py`): `POST /api/ml/uninstall` `{extra, consent, force}` queues
  `ml_uninstall_extra` on the `cpu` lane, only in the managed environment (any other is `ml_env_external`) and
  only for an extra its `state.json` records. It removes the **exclusive** top-level packages of the extra
  (`removable_packages` of `ml/catalog/extras.py`): its requirements minus those of the extras that stay, the core
  (`CORE_REQUIREMENTS`, equal to `dependencies` of `pyproject.toml`) and the app itself, so removing `ml` while
  `sam` stays keeps torch. Without `consent` the answer is `uninstall_consent_required` with the versions whose
  family needs the extra, how many are current and the projects; when one is current the request also needs
  `force` (`extra_in_use`). The job stops the processes whose program is in the environment (an idle worker
  holds a `.pyd` on Windows), runs `pip uninstall --yes`, stops them again and tries once more when pip fails,
  then forgets the extra in `state.json` and runs the probe again (after a cancel or a failure too). Labels,
  images and versions are never deleted; `GET .../models` marks each card `needs_reinstall` when its family lacks
  its extra, and predicting with it is `family_not_installed`.
- **Rebuilding and deleting the managed environment** (`ml/envs/rebuild.py`, `ml/envs/files.py`):
  `POST /api/envs/ml/rebuild` and `DELETE /api/envs/ml`, both `{consent}`, queue `ml_env_rebuild` and
  `ml_env_delete` (`uninstall_consent_required`, `ml_env_external` when `CONTINUOUS_LEARNING_ML_PYTHON` is set,
  `ml_env_busy`). Only `<home>/envs/ml` is deleted: it is resolved and must stay inside the resolved home, and a
  folder that is a symbolic link or a junction is refused, so nothing outside the home is reached; links inside
  it are removed without being entered. The processes of the environment are stopped before each try. Rebuild
  makes the venv again, chooses the torch index again and installs the extras of `state.json` in one pip run;
  delete makes the Python of the server the ML Python again. The probe runs again at the end.
- **Caches of the workers**: `ml/core/runner.py` gives each worker `TORCH_HOME`, `HF_HOME` and `HF_HUB_CACHE` under
  `<home>/cache/` (`torch`, `hf`, `hf/hub`), so a library that downloads on its own never writes to the global
  caches of the person. It also sets `USE_HUB_KERNELS=NO`: transformers 5 would otherwise fetch compiled layers
  from the Hub at each load and at each switch between training and inference, without the consent of the
  download, and a training would ask the Hub once per step until the Hub refuses.
- **Clearing the caches** (`ml/core/caches.py`): the kind is an allowlist, never a path. Each folder is joined to the home,
  resolved and must stay inside the resolved home (`is_relative_to`); the folder, or one above it inside the home, that
  is a symbolic link or a junction is refused (`cache_not_clearable`) before anything is deleted, and a link found
  inside a cache is removed as a link, never followed. The cache of pip of the person (outside the home) is never
  touched: the app's installs use `<home>/cache/pip` (`--cache-dir`). The rule `CacheBusy` of `ml/core/cleanup.py` applies
  to every kind. Settings shows the components (`components-card.js`) and the caches (`storage-card.js`) from
  `GET /envs`, `GET /families`, `GET /cache` and `GET /storage`.
- Pretrained weights come from an allow-list (the catalogue of `ml/catalog/components.py`, downloaded by `ml/catalog/weights.py`: id, repo, **pinned revision**, expected sha256,
  dims, size, licence, `needs_token`, `cacheable`); anything else needs explicit confirmation. The cache is
  opt-in, shows consent, size and a delete button; `HF_HUB_OFFLINE=1` once complete. Gated weights (DINOv3,
  SAM 3): token only in the keyring, passed to the worker by environment variable, never in `spec.json`, logs or
  cards.

---

## 11. Testing strategy

- **Tests mirror the source tree**: `src/continuous_learning/x/y.py` -> `tests/continuous_learning/x/test_y.py`,
  enforced by a rule test. The rule test does not check JavaScript, and there are no JavaScript tests.
- **No network and no model download in tests**: an autouse fixture blocks non-loopback connections, sets
  `HF_HUB_OFFLINE=1`, and points `TORCH_HOME` / `HF_HOME` at a non-existent temp directory. Real-model tests are
  marked `ml` and opt-in.
- **FakeBackbone** lives in `tests/` (never in `src`). It goes through the **same preprocessing path**
  (decode, EXIF, resize, normalise), so EXIF/CMYK/alpha tests mean something. Projection is derived from a seed
  and the name with `Generator(PCG64(seed))` (never global `np.random.seed`), float64 rounded to 6 decimals
  before L2, same result on Linux and Windows. A tiny random ViT from timm (`pretrained=False`, 2 blocks, dim
  32) covers torch, timm and ONNX plumbing without network.
- **Contract tests** shared by fake, tiny ViT and real backbones: shape, dtype, norm 1, determinism, batch
  invariance (`atol`), error on an invalid image.
- **Synthetic image generator** `make_image(class_id, seed)`: texture + colour + frequency per class, noise per
  seed, to build separable classes, confusable classes, near-duplicates (same group), OOD and corrupt files,
  without large binaries in git.
- **Fake family** (`ml/workers/fake.py`, NumPy only, manifest in `ml/families/fake-memory/`) embeds with a hash
  and, through test-only knobs in `spec.test`, simulates a crash, a silent worker, an invalid line, a worker that
  ignores cancel and a child process: runner, watchdog, cancel and queue tests need no torch.
- **Golden and property tests** (oracles from scikit-learn / scipy under `[dev]`): macro-F1, balanced accuracy,
  AUROC, exact McNemar vs `binomtest`, Wilson interval, ridge primal vs dual; hand-computed confusion matrices;
  identical models give difference exactly 0 and "No clear difference"; swapping candidate and current flips the
  sign; reordering images changes nothing; verdict table of edge cases (5 vs 6 discordant, 9 vs 10 per class,
  changed check set, new class, interval touching zero); Monte Carlo interval coverage between 92% and 98% for
  n = 20, 50, 200 (marked `slow`, weekly); k-NN threshold on Gaussians with a known answer; under 3 examples per
  class returns "not enough data", not a threshold.
- **Rules tests** (`tests/rules/`), existing: `test_layout` (mirror tests), `test_no_nested` (no nested def or
  class), `test_imports_top` (imports at top), `test_core_light` (only `ml/workers/` may import torch,
  scikit-learn or opencv), `test_workers_isolated` (workers import only the standard library, NumPy, the
  heavy ML packages and their neighbours, never `continuous_learning`), `test_family_manifests` (every
  in-tree manifest validates),
  `test_i18n_parity`, `test_contrast` (reads `app.css`, resolves `light-dark()`, AA on every pair including
  "soft" ones), `test_labels_never_overwritten_by_model` and `test_changed_tests` (helper that picks the tests of the changed files).
- **UI (Playwright)** against a real server on the test port. Matrix: pt/en x light/dark (forced by `data-theme`
  and `emulateMedia colorScheme`) x widths 375, 768, 1280, 1920, 2560. For every combination of the flow
  *import -> label -> suggest -> accept -> save*: no horizontal scroll (`scrollWidth <= innerWidth`), no truncated
  button text, content uses the full width, axe-core clean (contrast, aria, accessible names), keyboard-only
  flow, shortcuts by `event.code` and silent while a text field has focus, every dialog closes by button and Esc
  and returns focus, no missing i18n key or hard-coded text, plurals right. Real screenshots are attached to pull requests;
  no pixel diffing.
- **Persona scenarios**: cancel mid-import or mid-embed, double-click "Learn", reload with a job running, delete a
  class in use, wrong files (PDF, HEIC, WebP, 16-bit TIFF, CMYK, animated GIF, SVG, 0 byte, truncated JPEG, zip),
  100 MP and decompression-bomb images, duplicates by content and by name, one-class labelling, power loss
  during a label write, workspace in a sync folder, two tabs, orphan lock, rename or merge a class with a job
  running, edit the check set after seeing results, `force` promotion, 50,000 images and 100 versions, corrupt
  `npy` or JSON, disk full.

---

## 12. CI and repository rules

GitHub Actions jobs:

| Job | Content |
|---|---|
| `checks` | ruff check + format, mypy strict, pytest with coverage over 80% (`-m "not integration and not gpu"`); ubuntu and windows on Python 3.12 on every pull request, plus macOS in its own workflow on every push to `main` (a missing runner there does not turn `main` red); checkout and temp directory in a path with accents and spaces |
| `package` | build the wheel, version from setuptools-scm, venv without extras, `continuous-learning --version`, start the server, fetch the pages, assert `sys.modules` has no torch |
| `ml-workers` | torch CPU, `-m ml`, no skip for missing packages, own coverage of at least 75%; Windows weekly and non-blocking |
| `slow` | weekly statistical tests |

CI is CPU-only with fake backbones; real-model tests are opt-in. Python 3.12 only (`requires-python`), the version the CI tests. No secrets in logs or cards.

Tests marked `gpu` never run in CI. They cover what a CPU run cannot: the probe and `auto` with a CUDA device,
a backbone worker on `cuda:0` that gives the vectors of the CPU, and a fine-tuning on `cuda:0` whose saved
weights answer the same on the CPU (random weights, nothing downloaded). Run them with `pytest -m gpu` where the
ML Python (`CONTINUOUS_LEARNING_ML_PYTHON`, else the Python of the tests) has torch with CUDA; without a CUDA
device they are skipped.

Commit and pull request rules are in [../CONTRIBUTING.md](../CONTRIBUTING.md).

---

## 13. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| Few examples: few-shot out of domain is weak (NEU-DET at most 23.7 mAP) | Wrong expectation | Present as a **labelling accelerator**; metrics with intervals; "No clear difference" is normal |
| Small check set, peeking | Promotes a worse model | Floors, blind labelling, candidate counter, no auto-promotion |
| Throughput unknown per device | Slow UX | `bench`, device-aware defaults, interactive priority, background reindex |
| One JSON per image does not scale past about 50,000 images | Slow listing | In-memory index saved to `labels.index.json` (implemented, tested with 5,000 labels); `Labels` is the one interface, so SQLite could replace the files later without an API change |
| Windows sync folders or antivirus block `os.replace` | Sporadic write failures | Retries with growing delay; warning when the workspace is in a sync folder |
| torch/timm pin breaks CI | Red CI | one table of pinned requirements (`ml/catalog/extras.py`, kept equal to `pyproject.toml` by a test); `ml-workers` on Linux, Windows weekly |
| Path exposure via folder import | Read outside root | resolve paths, refuse `..` and escaping symlinks, roots chosen in the UI, traversal tests |
| Sensitive data in images | Confidentiality | Everything local; no uploads; weights only downloaded; GPS EXIF stripped on export |
| Gated-weight tokens | Secret leak | keyring + process environment only; masked in logs |
| Scope grows (3 types x 3 families) | Late delivery | One functionality at a time, each complete; classification before detection and segmentation |

---

## 14. Why these choices

Short rationales behind the choices that shape the architecture.

| Choice | Why |
|---|---|
| Memory + head instead of retraining | With a frozen backbone and cached embeddings, a refit is fast, nothing is forgotten (all data kept) and suggestions can update on every label |
| Head recomputed from scratch on each update | With small n a refit is cheap; subtracting from `XᵀX` accumulates error and class weights change globally when counts change, which breaks incremental sums. Revisit only if `bench` shows it is slow |
| One primary metric per annotation type, fixed in advance | No metric shopping; McNemar only confirms |
| Check set random, stratified by class and group, labelled blind | Selection by centroids or by active learning is not an i.i.d. sample, and anchoring on suggestions biases labels; the bootstrap by group stops near-duplicates from narrowing intervals |
| Explicit provenance | An explicit, testable rule: what a person saw is trusted, what a model guessed is not. Batch acceptance is not a training example by default (opt-in) so the model does not reinforce its own guesses; one-by-one acceptance counts because it was reviewed |
| Uncertainty wording "Likely / Uncertain / Don't know" | "Confident" suggests a calibrated probability; k-NN distance and margin are not. No percentages for tiny n; intervals always with n |
| Tiling off by default, cache keyed by `(image, tile)` | Five views cost 5x and make labels multiple-instance; the layout keeps the door open without a migration |
| Fake backbone only in `tests/` | A fake in `src` could leak to users and produce meaningless results; contract tests are shared by real and fake backbones |
| Near-duplicate groups by embedding | Manual groups are never filled in; leakage between support and check set inflates metrics |
| Decode mode and preprocessing in the embedding fingerprint | `Image.draft()`, resample filter, EXIF, colour profile and Pillow version change the pixels |
| New class allowed at any time | The verdict compares only classes known to both versions, so a new class never makes versions incomparable |
| Light core, ML in subprocess workers | Fast install and CI; crashes and RAM are isolated; the workers can pin their own versions. scikit-learn is only a test oracle |
| One JSON per label with `rev` | Small atomic autosave and several browser tabs without rewriting a big file |
| One heavy job per device lane, no preemption | Responsive UI and predictable resources |
| Making a version current is never automatic | Regression control: a person chooses it; choosing an earlier version again only moves a pointer |
| Own annotation tool | The loop needs latency under 100 ms; exchange with other tools is by standard files (CVAT, COCO, YOLO) |
| Original images stored once per workspace | The same bytes in two projects cost one file; thumbnails are plain cache; a project keeps only its index |
| Warm worker deferred | Statefulness and RAM risk; only if `bench` shows frequent embedding of few images |
| Not used: ProbCover, KS drift test, centroid check set | ProbCover lost to k-means on foundation features; a "Don't know" fraction per batch is explainable at 30 images; centroids are the most typical images and inflate the metric |
| LLM and VLM out of scope | Weak for abstract concepts; the project is computer vision only |
