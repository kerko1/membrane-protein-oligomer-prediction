#!/usr/bin/env bash
# Stepwise CD-HIT redundancy filtering: 90% -> 75% -> 60% -> 50% -> 40% identity.
#
# Clustering in decreasing steps (instead of jumping straight to 40%) is the
# approach recommended by the CD-HIT manual for low identity thresholds. The word
# size (-n) is lowered with the threshold as CD-HIT requires.
#
# Usage:
#   scripts/run_cd_hit.sh input.fasta output.fasta
#
# Environment:
#   CD_HIT       cd-hit executable (default: cd-hit on PATH)
#   CD_HIT_LOG   log file (default: logs/cd_hit_pipeline.log); overwritten each run
#   CD_HIT_ARGS  extra arguments for every step, e.g. "-T 4 -M 16000"
set -euo pipefail

if [[ $# -ne 2 ]]; then
    echo "Usage: $0 input.fasta output.fasta" >&2
    exit 1
fi

input=$1
output=$2
CD_HIT=${CD_HIT:-cd-hit}
LOG_FILE=${CD_HIT_LOG:-logs/cd_hit_pipeline.log}
read -r -a EXTRA_ARGS <<< "${CD_HIT_ARGS:-}"

if ! command -v "$CD_HIT" >/dev/null 2>&1; then
    echo "Error: '$CD_HIT' not found (install CD-HIT or set CD_HIT)" >&2
    exit 1
fi
if [[ ! -f "$input" ]]; then
    echo "Error: input file '$input' does not exist" >&2
    exit 1
fi

mkdir -p "$(dirname "$LOG_FILE")"
: > "$LOG_FILE"

tmpdir=$(mktemp -d)
cleanup() { rm -rf "$tmpdir"; rm -f "${output}.clstr"; }
trap cleanup EXIT

# identity  word_size
STEPS=(
    "0.9  5"
    "0.75 5"
    "0.60 4"
    "0.50 3"
    "0.40 2"
)

current=$input
n_steps=${#STEPS[@]}
for i in "${!STEPS[@]}"; do
    read -r identity word <<< "${STEPS[$i]}"
    step=$((i + 1))
    if [[ $step -eq $n_steps ]]; then
        next=$output
    else
        next="$tmpdir/step${step}.fasta"
    fi

    echo "Running step $step/$n_steps (identity $identity)..."
    echo "=== STEP $step (c=$identity, n=$word) ===" >> "$LOG_FILE"
    if ! "$CD_HIT" -i "$current" -o "$next" -c "$identity" -n "$word" "${EXTRA_ARGS[@]}" >> "$LOG_FILE" 2>&1; then
        echo "Error: CD-HIT step $step failed; see $LOG_FILE" >&2
        tail -n 20 "$LOG_FILE" >&2
        exit 1
    fi
    echo "" >> "$LOG_FILE"
    current=$next
done

echo "Done. Final output: $output"
echo "Full CD-HIT log: $LOG_FILE"
