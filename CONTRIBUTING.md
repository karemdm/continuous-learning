# Contributing

## Workflow

1. Start from an updated `main`: `git checkout main && git pull --rebase`, then branch (`feat/...`, `fix/...`,
   `docs/...`).
2. Make **small, single-subject PRs**. One subject per PR, with its tests, docs and i18n.
3. Before merging, `git rebase origin/main`.
4. Merge only with **all CI checks green**, using **rebase merge**.
5. Releases: milestones `v0.N` are themes; releases vary mostly in the **third number**. Every completed
   user-visible operation ships as its own patch release (`v0.N.0`, `v0.N.1`, ...). Pure infrastructure PRs get no
   release and ship with the next operation. Bump the minor only when a new theme starts. See
   [docs/ROADMAP.md](docs/ROADMAP.md).
6. Commit messages and PR descriptions carry **no AI attribution** of any kind.
7. Check every UI change in the real app (desktop and phone widths, light and dark, pt and en) and attach real
   screenshots to the PR.

## Code rules

- **Tests mirror the source**: `src/continuous_learning/x/y.py` -> `tests/continuous_learning/x/test_y.py`. A rule
  test enforces it. JavaScript tests (`tests/js/<path>.test.mjs`) are planned; there are none yet.
- **No nested `def` or `class`.**
- **Imports at the top** of the file.
- **Google-style docstrings** with `Args:` and `Returns:` (and `Raises:` where it applies).
- **Typing everywhere**, checked with strict `mypy`.
- **ruff** for lint and format; **pre-commit** installed and passing. Its pytest hook runs only the tests of the changed files (their mirror tests, the page tests for interface files, the repository rules; everything when the configuration changes: `tools/changed_tests.py`). Run `python -m pytest` for the whole suite; CI always runs it.
- **Coverage above 80%.**
- **Texts**: pt and en are pure (no mixing); in pt, technical terms stay in English (dataset, embedding, batch,
  epoch, frame, grid, checkpoint, few-shot, fine-tuning). All UI text lives in `i18n/pt.json` and `en.json`.
- The core never imports torch; ML code lives in workers that do not import the server package.
- No network and no model download in tests; real-model tests are marked and opt-in.
- No secrets in code, logs or cards.

## Working rules

- **Temporary files never go on the Desktop** (or in the repository); use a temp directory.
- **Heavy jobs run one at a time** (benchmarks, training, embedding of large sets).
- Remove work directories and branches once merged.

Design background: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/UX.md](docs/UX.md).
