#!/usr/bin/env bash
set -euo pipefail

if (( $# < 1 || $# > 2 )) || [[ ${2:-} != "" && ${2:-} != --apply ]]; then
    printf 'Usage: bash scripts/prune_checkpoints.sh <run_name|output/run_name> [--apply]\n' >&2
    exit 2
fi

run_name=${1%/}
run_name=${run_name#./}
run_name=${run_name#output/}
if [[ -z $run_name || $run_name == */* || $run_name == . || $run_name == .. ]]; then
    printf 'Expected a single run name under output/: %s\n' "$1" >&2
    exit 2
fi

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
run_dir="$repo_dir/output/$run_name"
if [[ ! -d $run_dir || -L $run_dir ]]; then
    printf 'Not a run directory (or is a symlink): %s\n' "$run_dir" >&2
    exit 1
fi

shopt -s nullglob
checkpoints=()
for path in "$run_dir"/checkpoint-*; do
    name=${path##*/}
    if [[ -d $path && ! -L $path && $name =~ ^checkpoint-[0-9]+$ ]]; then
        checkpoints+=("$name")
    fi
done

if (( ${#checkpoints[@]} == 0 )); then
    printf 'No checkpoints found in %s\n' "$run_dir"
    exit 0
fi

sorted=$(printf '%s\n' "${checkpoints[@]}" | LC_ALL=C sort -t - -k2,2n)
mapfile -t checkpoints <<< "$sorted"
last_index=$((${#checkpoints[@]} - 1))
latest=${checkpoints[last_index]}
printf 'Keep: %s/%s\n' "$run_dir" "$latest"

for name in "${checkpoints[@]:0:last_index}"; do
    if [[ ${2:-} == --apply ]]; then
        rm -rf -- "$run_dir/$name"
        printf 'Deleted: %s/%s\n' "$run_dir" "$name"
    else
        printf 'Would delete: %s/%s\n' "$run_dir" "$name"
    fi
done

if (( last_index > 0 )) && [[ ${2:-} != --apply ]]; then
    printf 'Dry run. Pass --apply to delete the listed checkpoints.\n'
fi