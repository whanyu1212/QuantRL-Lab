#!/usr/bin/env bash
# Prepare a version bump locally for review. Publishing is handled by GitHub Releases.
set -euo pipefail
cd "$(dirname "$0")"

if [[ $# -ne 1 || ! $1 =~ ^(patch|minor|major)$ ]]; then
    echo "Usage: ./release.sh patch|minor|major" >&2
    exit 1
fi

status=$(git status --porcelain)
if [[ -n $status ]]; then
    echo "Start with a clean worktree on a release preparation branch." >&2
    exit 1
fi

uv lock --check
uv run --locked --extra dev ruff check src tests examples
uv run --locked --extra dev ruff format --check src tests examples
HF_HUB_OFFLINE=1 uv run --locked --extra dev --extra ml pytest tests/ -m "not integration"

uv version --bump "$1" --no-sync
uv lock --check
bash scripts/check-wheel.sh
version=$(uv version --short)
echo "Prepared $version locally. Update CHANGELOG.md and submit pyproject.toml, uv.lock and the changelog for review."
echo "After merge, publish a GitHub Release tagged v$version at the reviewed commit to trigger PyPI publishing."
