#!/usr/bin/env bash
# Cut a release: validate semver, check version parity across pyproject.toml,
# src/local_alphaevolve/__init__.py, and skills/algo-evolve/SKILL.md, verify a
# clean synced main branch, create an annotated tag, and push it to origin.
#
# Usage: bash scripts/release.sh v0.2.0
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

version="${1:-}"
if [[ ! "$version" =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    echo "usage: bash scripts/release.sh vMAJOR.MINOR.PATCH (e.g. v0.2.0)" >&2
    exit 1
fi
plain_version="${version#v}"

if git rev-parse "$version" >/dev/null 2>&1; then
    echo "error: tag $version already exists" >&2
    exit 1
fi

branch="$(git rev-parse --abbrev-ref HEAD)"
if [ "$branch" != "main" ]; then
    echo "error: releases must be cut from main (currently on $branch)" >&2
    exit 1
fi

if [ -n "$(git status --porcelain)" ]; then
    echo "error: working tree is not clean" >&2
    exit 1
fi

python3 - "$plain_version" <<'PY'
import pathlib, re, sys, tomllib

expected = sys.argv[1]
pyproject = tomllib.loads(pathlib.Path("pyproject.toml").read_text("utf-8"))
pkg_ver = pyproject["project"]["version"]
init_text = pathlib.Path("src/local_alphaevolve/__init__.py").read_text("utf-8")
init_match = re.search(r'^__version__\s*=\s*"([^"]+)"', init_text, re.MULTILINE)
init_ver = init_match.group(1) if init_match else None
skill_text = pathlib.Path("skills/algo-evolve/SKILL.md").read_text("utf-8")
skill_match = re.search(r'^\s*version:\s*"([^"]+)"', skill_text, re.MULTILINE)
skill_ver = skill_match.group(1) if skill_match else None

mismatches = []
if pkg_ver != expected:
    mismatches.append(f"pyproject.toml ({pkg_ver})")
if init_ver != expected:
    mismatches.append(f"__init__.py ({init_ver})")
if skill_ver != expected:
    mismatches.append(f"skills/algo-evolve/SKILL.md ({skill_ver})")
if mismatches:
    sys.exit(f"error: version mismatch vs {expected}: {', '.join(mismatches)}")
PY

git fetch origin main
if [ "$(git rev-parse HEAD)" != "$(git rev-parse origin/main)" ]; then
    echo "error: local main is not in sync with origin/main" >&2
    exit 1
fi

git tag -a "$version" -m "Release $version"
git push origin "$version"
echo "Pushed tag $version — GitHub Actions will publish the GitHub Release."
