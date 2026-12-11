#!/usr/bin/env bash
# Submit the AlphaFold 3 data pipeline (MSA) for every JSON in the input directory as
# one SLURM array, or only for those without output yet (--missing-only).
#
# Usage:
#   scripts/submit_msa.sh [--missing-only] [-t THROTTLE] [-y]
#
# Options:
#   --missing-only   only submit inputs whose AF3 output (<name>_data.json) is missing
#   -t THROTTLE      max concurrent array tasks (default: 5)
#   -y               do not ask for confirmation
#
# Environment:
#   PROJECT_DIR (default /bigdisk/users/kornel/holigomers), INPUT_DIR, OUTPUT_DIR,
#   LOG_DIR, SBATCH (sbatch executable). Everything is passed on to af3_msa.slurm.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_DIR=${PROJECT_DIR:-/bigdisk/users/kornel/holigomers}
INPUT_DIR=${INPUT_DIR:-$PROJECT_DIR/data/msa_inputs}
OUTPUT_DIR=${OUTPUT_DIR:-$PROJECT_DIR/data/msa_runs}
LOG_DIR=${LOG_DIR:-$PROJECT_DIR/logs}
SBATCH=${SBATCH:-sbatch}
SLURM_SCRIPT=${SLURM_SCRIPT:-$SCRIPT_DIR/slurm/af3_msa.slurm}

MISSING_ONLY=false
THROTTLE=5
ASSUME_YES=false
while [[ $# -gt 0 ]]; do
    case $1 in
        --missing-only) MISSING_ONLY=true; shift ;;
        -t) THROTTLE=$2; shift 2 ;;
        -y) ASSUME_YES=true; shift ;;
        -h|--help) sed -n '2,17p' "$0"; exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

mkdir -p "$LOG_DIR"
LIST_FILE="$LOG_DIR/msa_jobs_$(date '+%Y%m%d_%H%M%S')_$$.txt"
: > "$LIST_FILE"

# AF3 lower-cases job names for its output directories, so check both spellings.
has_output() {
    local name=$1 dir
    for dir in "$OUTPUT_DIR/$name" "$OUTPUT_DIR/${name,,}"; do
        compgen -G "$dir/*_data.json" >/dev/null && return 0
    done
    return 1
}

total=0
for json_file in "$INPUT_DIR"/*.json; do
    [[ -e "$json_file" ]] || continue
    name=$(basename "$json_file" .json)
    total=$((total + 1))
    if [[ "$MISSING_ONLY" == true ]] && has_output "$name"; then
        continue
    fi
    basename "$json_file" >> "$LIST_FILE"
done

n_jobs=$(wc -l < "$LIST_FILE")
echo "Inputs found: $total; to submit: $n_jobs (list: $LIST_FILE)"
if [[ "$n_jobs" -eq 0 ]]; then
    echo "Nothing to submit."
    exit 0
fi

if [[ "$ASSUME_YES" != true ]]; then
    read -r -p "Submit $n_jobs array tasks (max $THROTTLE at once)? [y/N] " answer
    [[ "$answer" =~ ^[Yy]$ ]] || { echo "Cancelled."; exit 0; }
fi

"$SBATCH" \
    --array="1-${n_jobs}%${THROTTLE}" \
    --output="$LOG_DIR/af3_msa_%A_%a.out" \
    --error="$LOG_DIR/af3_msa_%A_%a.err" \
    --export="ALL,LIST_FILE=$LIST_FILE,INPUT_DIR=$INPUT_DIR,OUTPUT_DIR=$OUTPUT_DIR,PROJECT_DIR=$PROJECT_DIR" \
    "$SLURM_SCRIPT"
