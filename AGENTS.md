# Agent instructions

Python 3.12 project managed with `uv`. See [`README.md`](README.md) for the pipeline, CLI, and data licensing.

## Checks run on commit

The git pre-commit hooks (`.pre-commit-config.yaml`) already run formatting, linting, type checking, and the test suite (`ruff format`, `ruff check --fix`, `ty check`, `pytest`), plus the SPDX, lockfile, and attestation checks. Do not run these as a separate step before committing; just commit.

- The hooks must be installed once per clone. If `git rev-parse --git-path hooks/pre-commit` points to a missing file, run `uv run pre-commit install`.
- If a hook fails or modifies files, the commit did not happen. Fix any errors, re-stage your files, and commit again.
- The commit hook and CI run only the fast suite (`-m "not corpus"`) with coverage floors. Tests that need `data/downloads` are marked `@pytest.mark.corpus` and run on push, which takes a minute or more.
- If a coverage floor fails, add tests; do not lower the floor.
- Do not bypass the hooks with `--no-verify`.
- Running a single test while developing or debugging is fine.

## Commits and pull requests

Always commit your changes and push them to the feature branch; do not leave finished work uncommitted or unpushed.

1. Work on a feature branch, never directly on `main`.
2. Stage only the files you changed. The working tree may contain the user's own uncommitted work.
3. After the first commit, push with `git push -u origin HEAD` and make sure the branch has an open PR (`gh pr list --head "$(git branch --show-current)"`). If it has none, open a draft with `gh pr create --draft`.
4. After each later commit, push, and update the PR description with `gh pr edit` whenever it no longer matches the changes.
5. Keep the PR as a draft until all work is complete, then mark it ready with `gh pr ready`.

## Long-running commands

Keep the computer awake during long runs such as model training, corpus setup, and full evaluations:

- macOS: `caffeinate -is <command>`, for example `caffeinate -is uv run thomas setup`. For a process that is already running, use `caffeinate -is -w <pid>`.
- Linux with systemd: `systemd-inhibit --what=idle:sleep <command>`.
- If neither is available, run the command normally.
