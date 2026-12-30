#!/usr/bin/env bash
# Run from the repository root. See REPRODUCE.md for local inputs.
set -euo pipefail

: "${WORK:?Set WORK to an external directory}"
source_dir=research/meaning_linearize
out="$WORK/reports"
mkdir -p "$out" "$WORK/tmp"
export TMPDIR="$WORK/tmp" CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

linearize_module() {
    local module=$1
    shift
    python -m "research.meaning_linearize.$module" "$@"
}

linearize_pilot() {
    local tag=$1
    shift
    local entry=(pilot)
    case "$tag" in
        first) entry=(replay first pilot) ;;
        ufront|sfront|Au|As) entry=(replay fronted pilot) ;;
    esac
    linearize_module "${entry[@]}" "$out/$tag.json" "$WORK/$tag.json" "$@"
}

case "${1:-}" in
generate)
    cp "$source_dir"/*_grades.json "$source_dir"/*_s93.json "$source_dir"/*_t5.json "$out/"
    sources=("$S84/corpus.json" "$WIKI")
    linearize_module transfer "$UD" "$UD" "$WORK" "$out/transfer.json" \
        "$S84/corpus.json" "$S84/check.json" "$WIKI"
    cmp "$out/transfer.json" "$source_dir/transfer.json"
    linearize_module replay first train "$UD" "$WORK/initial.gz" "$out/train.json"
    linearize_module train "$UD" "$WORK/order2.json.gz" "$out/train2.json"
    linearize_pilot first "${sources[@]}" --profile "$WORK/initial.gz"
    cache=()
    if [[ -n "${S90_PAIRS:-}" ]]; then cache=(--s90-cache "$S90_PAIRS"); fi
    linearize_pilot baseline "${sources[@]}" --baseline "${cache[@]}"
    for prefix in u s; do
        parser=()
        tag=second
        if [[ $prefix = s ]]; then
            parser=(--slovnet "$ALT")
            tag=third
        fi
        linearize_pilot "$tag" "${sources[@]}" --profile "$WORK/order2.json.gz" "${parser[@]}"
        linearize_pilot "${prefix}add" "${sources[@]}" --profile "$WORK/order2.json.gz" --expanded "${parser[@]}"
        linearize_pilot "${prefix}front" "${sources[@]}" --fronted "${parser[@]}"
        linearize_pilot "${prefix}fit" "${sources[@]}" "$WORK/A.json" --fronted "${parser[@]}"
        for block in A B; do
            linearize_pilot "$block$prefix" "$WORK/$block.json" --fronted "${parser[@]}"
        done
    done
    linearize_pilot Cu "$WORK/C.json" --fronted
    linearize_module merge "$out" "$WORK" broad second third uadd sadd ufront sfront
    linearize_module merge "$out" "$WORK" fit ufit sfit
    linearize_module merge "$out" "$WORK" A-joined Au As
    linearize_module merge "$out" "$WORK" B-joined Bu Bs
    linearize_module merge "$out" "$WORK" C-joined Cu
    linearize_module overlap "$out" "$WORK" B A C
    ;;
rescore)
    priors=()
    for tag in first second third ufront sfront broad A-joined B-joined C-joined; do
        linearize_module score "$CT2" "$SPIECE" "$out/$tag.json" "$WORK/$tag.json" \
            "$out/${tag}_t5.json" "${priors[@]}"
        priors+=(--prior "$out/${tag}_t5.json")
    done
    linearize_module ensemble "$out" "$WORK" "$out/pool_s93.json" "$out/pool.json" \
        --base "$TINY2" --network "$RANK"
    linearize_module ensemble "$out" "$WORK" "$out/front_s93.json" "$out/front.json" \
        --names ufront sfront --base "$TINY2" --network "$RANK"
    linearize_module ratings "$out" "$WORK" broad A-joined B-joined --base "$TINY2" --network "$RANK"
    ;;
reports)
    for tag in first second third broad; do
        linearize_module report "$out/$tag.json" "$WORK/$tag.json" "$out/baseline.json" \
            "$WORK/baseline.json" "$out/${tag}_grades.json" "$out/${tag}_t5.json" "$out/${tag}_report.json"
    done
    linearize_module ensemble "$out" "$WORK" "$out/pool_s93.json" "$out/pool.json"
    linearize_module ensemble "$out" "$WORK" "$out/front_s93.json" "$out/front.json" --names ufront sfront
    linearize_module ratings "$out" "$WORK" broad A-joined B-joined
    linearize_module paired "$out" "$WORK" fit
    linearize_module operating_point "$out" "$WORK" fit --prior A-joined ufront sfront --baseline baseline A-ref
    for block in A B C; do
        linearize_module paired "$out" "$WORK" "$block-joined" --baseline "$block-ref"
        linearize_module operating_point "$out" "$WORK" "$block-joined" --baseline "$block-ref"
    done
    ;;
style)
    linearize_module style "$out" "$WORK" "$RUNTIME" "$S84/corpus.json" "$WIKI" "$out/style.json"
    ;;
*)
    printf '%s\n' 'Choose generate, rescore, reports or style.' >&2
    exit 2
    ;;
esac
