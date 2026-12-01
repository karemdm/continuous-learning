- Changelog fragments: each pull request adds one file in `changes/` instead of editing `## Unreleased`, so pull
  requests no longer conflict on CHANGELOG.md. `python tools/changelog.py` previews, checks and releases the
  fragments, and a pre-commit hook validates the ones under `changes/`.
