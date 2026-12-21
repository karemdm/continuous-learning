# Releasing

The version is never typed in the code: it is read from the git tag (setuptools-scm,
`[tool.setuptools_scm]` in pyproject.toml). A build of the tagged commit is the plain number (`0.5.1`); a
build of any later commit adds the short commit (`0.5.1+g1a2b3c4`), shown by `--version` and in the app.
Without any tag a build carries a placeholder version.
The team may tag a release.

1. **Check `main`.** The last `ci` run of `main` is green (lint, tests on Linux and Windows, ml workers, package,
   docker). The `macos` workflow is separate: if it failed on a test, fix it; if GitHub granted no macOS runner
   (the job was cancelled), re-run it, but do not wait for it.
2. **Update CHANGELOG.md** in a pull request: run `python tools/dev/changelog.py release X.Y.Z` (optionally
   `--date YYYY-MM-DD`; `python tools/dev/changelog.py preview` shows the entries first). It adds
   `## X.Y.Z - date` below `## Unreleased`, moves the entries of `changes/` there, newest issue first, and
   deletes the fragments. Merge it.
3. **Tag the merge commit of `main`** with an annotated tag:

   ```bash
   git switch main
   git pull
   git tag -a vX.Y.Z -m "Continuous Learning X.Y.Z"
   git push origin vX.Y.Z
   ```

4. **Wait for the `release` workflow** (Actions tab). It runs the whole CI on the tagged commit and stops when
   it is red. Then it builds the wheel and the sdist, checks their metadata (`twine check`) and that the
   version is the tag, and creates a **draft** release with both files. The notes of the draft are the
   `## X.Y.Z` section of CHANGELOG.md (`python tools/dev/changelog.py notes X.Y.Z` prints them).
5. **Review the draft** in **Releases**, try the wheel in a clean environment and publish it. Publishing starts
   the `image` workflow, which builds the Docker image of the tag and pushes it to GHCR as `:X.Y.Z` and
   `:latest`; nothing is pushed while the release is a draft.

If the workflow fails before the draft, nothing was published: fix `main`, delete and recreate the tag. A
published release is never retagged: release the next patch version.

## Which number changes

Each completed user-visible operation ships as its own **patch** release (the third number). The **minor**
number changes only when a new theme starts. A pure infrastructure pull request gets no release of its own: it
ships with the next operation.
