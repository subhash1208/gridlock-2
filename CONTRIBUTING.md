# Contributing Guidelines

This document defines the team workflow for contributing to Gridlock-2.

## Branch Strategy

- Default integration branch: `main`
- Personal feature branches: `feature/<name>`
- Example: `feature/subhash`
- Do not commit directly to `main`

## Local Setup

```bash
# From repo root
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

## Standard Workflow

1. Update your local `main`.
2. Create or switch to your feature branch.
3. Make small, focused commits.
4. Push branch to origin.
5. Open a PR from `feature/<name>` to `main`.
6. Address review comments and merge.

```bash
# Sync with remote main
git switch main
git pull --ff-only origin main

# Create or switch to your feature branch
git switch -c feature/<name>
# or: git switch feature/<name>

# Work, then commit
git add .
git commit -m "feat: short summary"

# Push
git push -u origin feature/<name>
```

## Commit Message Style

Use concise, scoped commit messages:

- `feat: add lag feature set for dominant geohashes`
- `fix: prevent leakage in target encoding split logic`
- `docs: update training and submission instructions`
- `chore: update dependencies and tooling`

## Pull Request Rules

- Base branch must be `main`.
- PR title should describe the outcome, not only the code change.
- Keep PRs focused (avoid mixing unrelated changes).
- Include a short test/validation summary.
- Link any related issue or tracking note.

### PR Checklist

- [ ] Branch is up to date with `main`
- [ ] No secrets or private keys were committed
- [ ] No raw/processed data files were committed
- [ ] Generated artifacts are excluded (`catboost_info/`, large outputs)
- [ ] Config changes are documented in the PR
- [ ] Basic run path was verified (training/prediction path affected by change)

## Data and Security Rules

- Never commit secrets in `.env` or code.
- Keep only templates like `.env.example` in git.
- Do not commit `data/raw/` or `data/processed/` contents.
- Do not commit large generated model artifacts unless explicitly required.

## ML-Specific Quality Rules

- Prefer config-driven changes (`configs/train_config.yaml`) over hardcoding.
- Prevent target leakage in feature engineering and validation.
- Keep train/validation split logic reproducible.
- Record key experiment assumptions in PR description.

## Resolving Conflicts

When `main` moves ahead:

```bash
git fetch origin
git switch feature/<name>
git rebase origin/main
# resolve conflicts
git push --force-with-lease
```

Use `--force-with-lease`, not `--force`.

## Communication Expectations (Team of 3)

- One owner per feature branch.
- Use draft PRs for early visibility.
- Request at least one review before merge.
- Prefer smaller PRs merged frequently over large delayed PRs.
