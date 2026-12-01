# Releasing

The version is never typed in the code: it is read from the git tag (setuptools-scm,
`[tool.setuptools_scm]` in pyproject.toml). Until the first tag exists a build carries version `0.0`.
The team may tag a release.

1. **Check `main`.** The last CI run of `main` is green.
2. **Update CHANGELOG.md** in a pull request: run `python tools/changelog.py release X.Y.Z` (optionally
   `--date YYYY-MM-DD`; `python tools/changelog.py preview` shows the entries first). It adds
   `## X.Y.Z - date` below `## Unreleased`, moves the entries of `changes/` there, newest issue first, and
   deletes the fragments. Merge it.
3. **Tag the merge commit of `main`** with an annotated tag:

   ```bash
   git switch main
   git pull
   git tag -a vX.Y.Z -m "Continuous Learning X.Y.Z"
   git push origin vX.Y.Z
   ```

4. **Wait for the `release` workflow** (Actions tab). It builds the wheel and the sdist, checks that the
   version is the tag and creates a **draft** release with both files.
5. **Review the draft** in **Releases**, try the wheel in a clean environment and publish it.

If the workflow fails before the draft, nothing was published: fix `main`, delete and recreate the tag. A
published release is never retagged: release the next patch version.

## Which number changes

Releases vary mostly in the **third** number. Each completed user-visible operation ships as its own patch
release (v0.1.0, v0.1.1, v0.1.2, ...). The **minor** number changes only when a new roadmap theme starts
(v0.2.0 is the first delivery of "Learn and suggest"). A pure infrastructure pull request gets no release
of its own: it ships with the next operation.
