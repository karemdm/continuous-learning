# Changelog fragments

Each pull request adds one file, `changes/<issue>-<short-slug>.md` (for example `changes/189-colour-picker.md`),
holding its changelog entry: one Markdown bullet starting with `- `, which may wrap over several lines.
Do not edit CHANGELOG.md in a pull request. A release runs `python tools/changelog.py release X.Y.Z`, which
moves the fragments into CHANGELOG.md and deletes them. This README.md is ignored by the tool.
