#!/usr/bin/env bash
# From an installed checkout. No network or API credentials required.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
cd "$here/../.."
work="$PWD/tmp/pdfs/wassermark"
dest="$PWD/output/pdf"
mkdir -p "$work/figures" "$dest"
export SOURCE_DATE_EPOCH=1798516800
export FORCE_SOURCE_DATE=1
python research/paper/figures/gen_fig_study.py "$work/figures"
python research/paper/tables.py "$work"
export TEXINPUTS="$here:$work:"
for pass in 1 2; do
  xelatex -no-shell-escape -halt-on-error -file-line-error -interaction=nonstopmode \
    -output-directory="$work" -jobname=wassermark-study research/paper/study.tex >"$work/build-$pass.log" || {
    tail -30 "$work/build-$pass.log"
    exit 1
  }
done
grep -E 'Warning|Overfull|Missing character|Output written' "$work/build-2.log" || true
python research/paper/qa.py "$work/wassermark-study.pdf"
cp "$work/wassermark-study.pdf" "$dest/wassermark-study.pdf"
