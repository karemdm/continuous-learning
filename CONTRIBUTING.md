# Contributing

## Workflow

1. Start from an updated `main`: `git checkout main && git pull --rebase`, then branch (`feat/...`, `fix/...`,
   `docs/...`).
2. Make **small, single-subject PRs**. One subject per PR, with its tests, docs and i18n.
3. Each PR adds **one changelog fragment**, `changes/<issue>-<short-slug>.md`, instead of editing CHANGELOG.md
   (see [changes/README.md](changes/README.md)).
4. Before merging, `git rebase origin/main`.
5. Merge only with **all CI checks green**, using **rebase merge**.
6. Releases follow [RELEASING.md](RELEASING.md). Planning (milestones, issues and their order) lives in GitHub
   milestones and issues, not in the repository documents.
7. Commit messages and PR descriptions carry **no AI attribution** of any kind.
8. Check every UI change in the real app (desktop and phone widths, light and dark, pt and en) and attach real
   screenshots to the PR.

## Code rules

- **Tests mirror the source**: `src/continuous_learning/x/y.py` -> `tests/continuous_learning/x/test_y.py`. A rule
  test enforces it. The rule test does not check JavaScript, and there are no JavaScript tests.
- **No nested `def` or `class`.**
- **Small files and functions**: a rule test fails above 1000 lines for a Python or JavaScript module, 800 for a
  CSS file and 100 per function. Split at a natural seam, never just to hit a number.
- **Imports at the top** of the file.
- **Google-style docstrings** with `Args:` and `Returns:` (and `Raises:` where it applies).
- **Typing everywhere**, checked with strict `mypy`.
- **ruff** for lint and format; **pre-commit** installed and passing (lint, format, mypy, changelog
  fragments; it runs no tests). Before pushing, run the tests of the changed files once:
  `python -m tools.dev.changed_tests <files>` (their mirror tests, the page tests for interface files, the
  repository rules). CI runs the whole suite on every pull request, in parallel (`pytest -n auto`).
- **Coverage above 80%.**
- **Texts**: pt and en are pure (no mixing); in pt, technical terms stay in English (dataset, embedding, batch,
  epoch, frame, grid, checkpoint, few-shot, fine-tuning). All UI text lives in `i18n/pt.json` and `en.json`.
- The core never imports torch; ML code lives in workers that do not import the server package.
- No network and no model download in tests; real-model tests are marked and opt-in.
- No secrets in code, logs or cards.
- **Browser tests** (`tests/e2e`, marker `e2e`) drive the interface in Chromium against a real server on a free
  port with a temporary data folder; they download and train no model. They skip when Playwright or its browser is
  missing. To run them: `pip install -e ".[dev,e2e]" -c constraints.txt`, `playwright install chromium`, then
  `pytest tests/e2e -p no:xdist`. `CL_REQUIRE_E2E=1` makes a missing browser fail instead of skip (CI does),
  `CL_E2E_BASE=http://127.0.0.1:<port>` reuses a server you started, and a failed test leaves a screenshot in
  `e2e-artifacts/`. CI runs them in their own job (`browser tests`), next to the tests job.

## Code layout

| Package | What it holds |
|---|---|
| `core/` | `config`, `errors` (and `errors_<area>`), `storage` (atomic JSON), `workspace`, `system_folders`, `scheduler` (the job queue) |
| `projects/` | `projects`, `classes`, `annotation_types`, `tasks`, `segmentation_merge` |
| `data/` | `examples`; `media/` (`images`, `thumbnails`, `masks`, the image store and ingest); `formats/` (`boxes`, `shapes`: the COCO, YOLO and CVAT XML files); `export/` (`dataset_export`, `plan`, `files`, `manifest`) |
| `data/importing/` | `jobs` (the `import_images` job), `reference_split`, and one folder per task: `classification/` (`labeled_*`), `detection/` (`box_*`), `segmentation/` (`shape_*`, `mask_import`) |
| `labeling/` | `labels`, `review`; `classes/` (the label index, queries, suggestions and review of classes); `boxes/` (`boxes`, `review`, `batch`, `accept`, `status`, `answers`, `labels`); `shapes/` (`shapes`, `geometry`, `answers`, `labels`, `pixels`, `imports`, and the masks: `mask_files`, `mask_parts`, `mask_answer`, `mask_review`) |
| `ml/` | `core/` (worker runner and protocol, split, groups, the shared training run, caches); `catalog/` (families, components, weights); `envs/` (device probe and ML environments); `embeddings/` (embeddings, heads, `ranking`); `learning/` (`learn`, `run`, `state`, `auto_learn`); `detection/` (`detect`, `choice`, `state`, `card`, `measure`, `predict`, `finetune*`, `box_*`); `segmentation/` (`segment`, `state`, `card`, `measure`, `predict`, `derived`, `sam*`, `mask_*`, `region_*`); `anomaly/` (`anomaly`, `learn`, `run`, `choice`, `scores`, `order`, `parts`); `measure/` (`measure`, `boxes`, `masks`, `regions`, `compare*`); `versions/` (`models`, `versions`, `promote`, `errors`, `model_export`, `export_description`); `workers/` (the only code that imports torch) |
| `web/` | `app`, `pages`, `guard`, `errors`, `api/` (one folder per area: `images`, `imports`, `labels`, `models`, `projects`, `system`), `templates/`, `static/` |
| `i18n/` | the pt and en texts |
| top level | `cli.py`, `paths.py` and `__main__.py` |

A module inside a package does not repeat the name of the package (`ml/anomaly/learn.py`, not
`ml/anomaly/anomaly_learn.py`); a prefix stays where it names something narrower than the package
(`data/importing/detection/box_coco.py`, `labeling/shapes/mask_review.py`).

Dependencies point down the list: `web` uses the domain packages, the domain packages use `core`, and `core`
uses nothing else of the application. Each package has one subject, and `tests/continuous_learning/` repeats
the same folders.

## Working rules

- **Temporary files never go on the Desktop** (or in the repository); use a temp directory.
- **Temporary environments and downloads live in a temp directory** (never in the repository) and are removed when the
  work ends. `python tools/dev/clean.py` removes the caches the tools leave in the repository (`--dry-run` lists them).
- **Heavy jobs run one at a time** (benchmarks, training, embedding of large sets).
- Remove work directories and branches once merged.

Design background: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/UX.md](docs/UX.md).
