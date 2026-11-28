# Changelog

Notable changes, newest first. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/)
and the versions follow [Semantic Versioning](https://semver.org/). The project has no tagged release yet.

The version of the package is read from the last git tag (`vMAJOR.MINOR.PATCH`), so there is no version
number to edit in the code. How a release is made is in [RELEASING.md](RELEASING.md).

## Unreleased

- Repository skeleton: package, `continuous-learning` command line, CI and repository rules.
- Error codes with pt and en texts (`errors.py`, `i18n/*.json`), atomic JSON files with `format_version`, migrations and a sync-folder check (`storage.py`), and settings read from `CONTINUOUS_LEARNING_*` (`config.py`).
- Workspace with `workspace.json`, id counters and a single-instance `workspace.lock` with orphan takeover (`workspace.py`); projects with stable ids, unique names, busy refusal and a recoverable trash (`projects.py`); classes with stable ids, palette colours, reorder and a label-count hook (`classes.py`); new error codes with pt and en texts.
