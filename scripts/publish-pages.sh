#!/usr/bin/env bash
# Publish only the already committed static dashboard, via a fast-forward push.
set -eu
cd "$(git rev-parse --show-toplevel)"
git diff --exit-code HEAD -- docs/
revision="$(git subtree split --prefix docs HEAD)"
git push origin "$revision:refs/heads/gh-pages"
