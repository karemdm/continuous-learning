# Releasing

The version is never typed in the code: it is read from the git tag (setuptools-scm,
`[tool.setuptools_scm]` in pyproject.toml). A build of the tagged commit is the plain number (`0.5.1`); a
build of any later commit adds the short commit (`0.5.1+g1a2b3c4`), shown by `--version` and in the `version` field of `GET /api/health`.
Without any tag a build carries a placeholder version.
Only the team tags a release.

1. **Check `main`.** The last `ci` run of `main` is green (lint, tests on Linux and Windows, ml workers, browser, package,
   docker). The `macos` workflow is separate: if it failed on a test, fix it; if GitHub granted no macOS runner
   (the job was cancelled), re-run it, but do not wait for it.
2. **Update CHANGELOG.md** in a pull request. Read the fragments first (`python tools/dev/changelog.py check`
   validates them, `preview` prints the entries): each is one clear sentence, with no duplicate or
   contradiction. Then run `python tools/dev/changelog.py release X.Y.Z --date YYYY-MM-DD`. It adds
   `## X.Y.Z - date` below `## Unreleased`, moves the entries of `changes/` there (numbered fragments newest
   issue first, then the others by name) and deletes the fragments. The pull request needs no fragment of its
   own. Merge it with **Rebase and merge**.
3. **Tag the merge commit of `main`** with an annotated tag:

   ```bash
   git switch main
   git pull --ff-only
   git tag -a vX.Y.Z -m "Continuous Learning X.Y.Z"
   git push origin vX.Y.Z
   ```

4. **Wait for the `release` workflow** (Actions tab). It runs the whole CI on the tagged commit and stops when
   it is red. Then it builds the wheel and the sdist, checks their metadata (`twine check`), that the version
   is the tag and that they hold the files meant for them, installs the wheel in a new environment and runs
   `continuous-learning --version`, and creates a **draft** release with the wheel, the sdist and
   `constraints.txt`. The notes of the draft are the `## X.Y.Z` section of CHANGELOG.md
   (`python tools/dev/changelog.py notes X.Y.Z` prints them; a section too long for a release body is cut at
   a whole entry and points to CHANGELOG.md).
5. **Review the draft** in **Releases**, try the wheel in a clean environment and publish it as the latest
   release:

   ```bash
   gh release edit vX.Y.Z --draft=false --latest
   ```

   Publishing starts the `image` workflow, which builds the Docker image of the tag and pushes it to GHCR as
   `:X.Y.Z` and `:latest`; nothing is pushed while the release is a draft.
6. **Check the image.** The `image` run is green and
   `docker run --rm ghcr.io/karemdm/continuous-learning:X.Y.Z --version` prints `X.Y.Z`. If only the `image`
   run failed, re-run it from the Actions tab: the release stays as it is.

If the `release` workflow fails before the draft, nothing was published: fix `main`, then delete and recreate
the tag (`git push --delete origin vX.Y.Z`, `git tag -d vX.Y.Z`, and step 3 again on the new commit). A
published release is never retagged: release the next patch version.

## Which number changes

Each completed user-visible operation ships as its own **patch** release (the third number). The **minor**
number changes only when a new theme starts. A pure infrastructure pull request gets no release of its own: it
ships with the next operation.
