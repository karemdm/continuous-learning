# Changelog

Notable changes, newest first. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the versions follow [Semantic Versioning](https://semver.org/).

The version of the package is read from the last git tag (`vMAJOR.MINOR.PATCH`), so there is no version
number to edit in the code. How a release is made is in [RELEASING.md](RELEASING.md).

## Unreleased

- Job queue (`scheduler.py`, `jobs.py`, `web/jobs_api.py`): an in-process scheduler with a `light` lane (one worker, FIFO), job records with progress, ETA (only after 5 s and 5% of the work), result and the error code and params of a failure, cooperative cancel (a queued job is cancelled at once, a running one at its next check, leaving the project consistent), and the last 200 finished jobs kept. The queue is persisted in `queue.json` (atomic, progress writes throttled); after a restart jobs that were queued or running become `failed` with the code `interrupted` and are never run again by themselves, and a clean shutdown cancels and joins the running job. API: `GET /api/jobs?project=`, `GET /api/jobs/{id}`, `POST /api/jobs/{id}/cancel`. Importing a folder or uploaded files is now the job `import_images`: the import routes answer 202 with the job (**breaking for the unreleased import API**, which used to return the report). New error codes `job_not_found`, `job_finished` and `interrupted` with pt and en texts.
- Image ingestion backend (`images.py`, `thumbnails.py`, `web/images_api.py`): ids are the first 16 hex digits of the SHA-256 of the bytes; originals are stored once per workspace under `store/`; each project keeps `images.json` (names, aliases, size, EXIF-upright dimensions, group, import time); the same bytes under other names become aliases; corrupted, truncated, empty, not-an-image, unsupported and too-large files are refused with a reason in the import report; 256 px WebP thumbnails are made atomically (JPEG `draft` and `reduce` for huge pictures) and the decompression-bomb limit is set explicitly. `Images.ingest` takes a progress callback and a cancel check, writes the index in batches and marks the project busy; removing images only edits the index. API: import a folder, upload files, list with pagination, remove, and serve `file` and `thumb` with caching headers and 304. New error codes with pt and en texts.

## 0.1.0 - 2026-11-28

First release: create and organise projects and their classes in a local web app (pt/en, light/dark, phone to wide
screen), on Windows, Linux and macOS with Python 3.12.

- Repository skeleton: package, `continuous-learning` command line, CI and repository rules.
- Error codes with pt and en texts (`errors.py`, `i18n/*.json`), atomic JSON files with `format_version`, migrations and a sync-folder check (`storage.py`), and settings read from `CONTINUOUS_LEARNING_*` (`config.py`).
- Workspace with `workspace.json`, id counters and a single-instance `workspace.lock` with orphan takeover (`workspace.py`); projects with stable ids, unique names, busy refusal and a recoverable trash (`projects.py`); classes with stable ids, palette colours, reorder and a label-count hook (`classes.py`); new error codes with pt and en texts.
- Local web server: `create_app` (workspace opened on startup, lock released on shutdown), the `LocalOnly` guard (foreign `Host` and cross-site `Origin`/`Referer` get 403), the `{detail, code, params}` error contract translated by `Accept-Language`, and the API for health, projects and classes (`web/`); the project list reports damaged folders apart instead of failing; `Projects.scan`, `Projects.edit` and `Classes.edit`; new error codes with pt and en texts.
- `continuous-learning serve [--port] [--open]` runs the server on `127.0.0.1` only, with a friendly message when the workspace is in use.
- UI shell (`web/pages.py`, `web/static`, `web/templates`): colour tokens with `light-dark()` and one colour per area, layout across the full width with a rail that becomes a bottom bar on phones, buttons, cards, chips, dialogs (always with Close, focus trap, Esc), toasts and empty state; pt/en texts with plurals served by `GET /api/i18n/{lang}`, light/dark/system theme and shortcuts by `event.code` that can be turned off; `test_contrast` checks WCAG AA in both themes. The class palette is darkened to mid-tones that keep 3:1 on both themes.
- CI runs the tests on Linux, Windows and macOS with Python 3.12, the only supported version.
- Projects page, New project dialog, project page with the classes panel and the onboarding empty state (`web/static/js/pages`, `web/static/js/components`, `projects.css`): cards with class-colour stripes and chips, create, rename, edit the description and delete (to the trash) with errors written next to the field, classes added, renamed in place, recoloured (palette or `#rrggbb`), reordered by drag and drop or with buttons, and deleted after a confirmation; the current project shows in the rail; damaged folders are listed apart; dates by `Intl`; pt and en texts; `test_contrast` also checks the text on the class-colour tints.
