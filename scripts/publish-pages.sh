#!/usr/bin/env bash
# Publish only the already committed static dashboard, via a fast-forward push.
set -eu
cd "$(git rev-parse --show-toplevel)"
git diff --exit-code HEAD -- docs/
tree="$(git rev-parse HEAD:docs)"
parent=()
if test -n "$(git ls-remote --heads origin refs/heads/gh-pages)"; then
    git fetch origin refs/heads/gh-pages:refs/remotes/origin/gh-pages
    if test "$tree" = "$(git rev-parse origin/gh-pages^{tree})"; then
        echo 'Dashboard already current'
        exit 0
    fi
    parent=(-p origin/gh-pages)
fi
revision="$(git commit-tree "$tree" "${parent[@]}" -m "Publish dashboard from $(git rev-parse --short HEAD)")"
git push origin "$revision:refs/heads/gh-pages"
