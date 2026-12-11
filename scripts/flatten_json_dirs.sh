#!/usr/bin/env bash
# Replace every sub-directory "<name>/" holding exactly one JSON file with "<name>.json".
#
# Used to turn per-job output directories (one JSON each) into a flat directory of
# JSON files. Directories with zero or several JSON files, or with any other content,
# are left untouched and reported, so nothing is deleted by accident.
#
# Usage:
#   scripts/flatten_json_dirs.sh [DIR]      (default: current directory)
set -euo pipefail

cd "${1:-.}"
shopt -s nullglob

moved=0
skipped=0
for dir in */; do
    name=${dir%/}
    files=("$dir"*)
    jsons=("$dir"*.json)
    if [[ ${#jsons[@]} -ne 1 || ${#files[@]} -ne 1 ]]; then
        echo "Skipping $name/: expected exactly one file and it must be .json (found ${#files[@]})" >&2
        skipped=$((skipped + 1))
        continue
    fi
    if [[ -e "$name.json" ]]; then
        echo "Skipping $name/: $name.json already exists" >&2
        skipped=$((skipped + 1))
        continue
    fi
    mv -- "${jsons[0]}" "$name.json"
    rmdir -- "$name"
    moved=$((moved + 1))
done

echo "Flattened $moved directories; skipped $skipped"
