#!/usr/bin/env bash
# Submit AlphaFold 3 inference for every JSON under an input directory as SLURM arrays.
#
# Jobs that already have a model in the output directory are skipped. A finished job is
# recognised in "<out>/<job>/" or in AF3's timestamped re-run directory
# "<out>/<job>_YYYYMMDD_HHMMSS/" - in both cases the file is "<job>_model.cif".
# Pending jobs are split into arrays of at most MAX_ARRAY_SIZE tasks (cluster limit);
# each array starts after the previous one has finished.
#
# Usage:
#   scripts/submit_inference.sh -i <input_dir> -o <output_dir> [options]
#
# Options:
#   -i DIR            input directory with AF3 JSON files (searched recursively; required)
#   -o DIR            AF3 output directory (required)
#   -t N              max concurrent tasks per array (default: 3)
#   -p PROFILE        default | quad5 | quad56   (default: default)
#                       default: unified memory + triton, 100 GB RAM, 24 h, any GPU node
#                       quad5:   newer ptxas + XLA attention, 24 GB, 2 h, node quad-5
#                       quad56:  same as quad5 on quad-5 or quad-6 (jobs <= ~2200 tokens)
#   --quad6-only      restrict to node quad-6 (48 GB GPU)
#   -n, --dry-run     list pending jobs but do not submit
#
# Environment:
#   PROJECT_DIR      (default /bigdisk/users/kornel/holigomers)
#   LOG_ROOT         (default $PROJECT_DIR/inference_logs); a fresh sub-directory per run
#   MAX_ARRAY_SIZE   (default 1000)
#   SBATCH           sbatch executable (default sbatch)
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_DIR=${PROJECT_DIR:-/bigdisk/users/kornel/holigomers}
LOG_ROOT=${LOG_ROOT:-$PROJECT_DIR/inference_logs}
MAX_ARRAY_SIZE=${MAX_ARRAY_SIZE:-1000}
SBATCH=${SBATCH:-sbatch}
SLURM_SCRIPT=${SLURM_SCRIPT:-$SCRIPT_DIR/slurm/af3_inference.slurm}

THROTTLE=3
PROFILE=default
QUAD6_ONLY=false
DRY_RUN=false
INPUT_DIR=""
OUTPUT_DIR=""

usage() { sed -n '2,27p' "$0"; exit "${1:-0}"; }

while [[ $# -gt 0 ]]; do
    case $1 in
        -i) INPUT_DIR=$2; shift 2 ;;
        -o) OUTPUT_DIR=$2; shift 2 ;;
        -t) THROTTLE=$2; shift 2 ;;
        -p) PROFILE=$2; shift 2 ;;
        --quad6-only) QUAD6_ONLY=true; shift ;;
        -n|--dry-run) DRY_RUN=true; shift ;;
        -h|--help) usage 0 ;;
        *) echo "Error: unknown option $1" >&2; usage 1 ;;
    esac
done
if [[ -z "$INPUT_DIR" || -z "$OUTPUT_DIR" ]]; then
    echo "Error: -i and -o are required" >&2
    usage 1
fi

case $PROFILE in
    default) GPU_PROFILE=unified_memory; PROFILE_FLAGS=() ;;
    quad5)   GPU_PROFILE=ptxas_xla; PROFILE_FLAGS=(--nodelist=quad-5 --mem=24G --time=02:00:00) ;;
    quad56)  GPU_PROFILE=ptxas_xla; PROFILE_FLAGS=("--nodelist=quad-5,quad-6" --mem=24G --time=02:00:00) ;;
    *) echo "Error: unknown profile $PROFILE" >&2; exit 1 ;;
esac
if [[ "$QUAD6_ONLY" == true ]]; then
    PROFILE_FLAGS+=(--nodelist=quad-6)
fi

# Seconds + PID make the directory unique even for back-to-back submissions.
LOG_DIR="$LOG_ROOT/$(date '+%Y_%m_%d__%H_%M_%S')_$$"
mkdir -p "$OUTPUT_DIR" "$LOG_DIR"
ALL_FILE="$LOG_DIR/all_jobs.txt"
COMPLETED_FILE="$LOG_DIR/completed_jobs.txt"
PENDING_FILE="$LOG_DIR/pending_jobs.txt"
MANIFEST_FILE="$LOG_DIR/manifest.csv"
: > "$ALL_FILE"; : > "$COMPLETED_FILE"; : > "$PENDING_FILE"

echo "=== AlphaFold 3 inference submission ==="
echo "Input:   $INPUT_DIR"
echo "Output:  $OUTPUT_DIR"
echo "Profile: $PROFILE ($GPU_PROFILE), throttle $THROTTLE"
echo "Logs:    $LOG_DIR"

# job list, one "name:dir" per line
find "$INPUT_DIR" -type f -name '*.json' -print0 | sort -z |
    while IFS= read -r -d '' json_file; do
        echo "$(basename "$json_file" .json):$(dirname "$json_file")"
    done > "$ALL_FILE"

is_complete() {
    local job=$1 f
    for f in "$OUTPUT_DIR/$job/${job}_model.cif" "$OUTPUT_DIR/${job}"_[0-9]*_[0-9]*/"${job}_model.cif"; do
        [[ -f "$f" ]] && return 0
    done
    return 1
}

while IFS=: read -r job dir; do
    if is_complete "$job"; then
        echo "$job:$dir" >> "$COMPLETED_FILE"
    else
        echo "$job:$dir" >> "$PENDING_FILE"
    fi
done < "$ALL_FILE"

n_all=$(wc -l < "$ALL_FILE")
n_done=$(wc -l < "$COMPLETED_FILE")
n_pending=$(wc -l < "$PENDING_FILE")
echo "Found $n_all jobs: $n_done already complete, $n_pending pending"

echo "job_name,task_id,gpu_node,status,start_time,end_time,duration_seconds" > "$MANIFEST_FILE"
while IFS=: read -r job _; do
    echo "$job,-,-,SKIPPED,-,-,-" >> "$MANIFEST_FILE"
done < "$COMPLETED_FILE"

if [[ "$n_pending" -eq 0 ]]; then
    echo "No pending jobs."
    exit 0
fi
if [[ "$DRY_RUN" == true ]]; then
    echo "Dry run; pending jobs are listed in $PENDING_FILE"
    exit 0
fi

split -l "$MAX_ARRAY_SIZE" -d -a 3 --additional-suffix=.txt "$PENDING_FILE" "$LOG_DIR/pending_chunk_"

PREV_JOB_ID=""
SUBMITTED=()
for chunk in "$LOG_DIR"/pending_chunk_*.txt; do
    count=$(wc -l < "$chunk")
    throttle=$(( count < THROTTLE ? count : THROTTLE ))
    flags=(
        "--array=1-${count}%${throttle}"
        "--output=$LOG_DIR/slurm_%A_%a.out"
        "--error=$LOG_DIR/slurm_%A_%a.err"
        "--export=ALL,JOBLIST=$chunk,OUTPUT_DIR=$OUTPUT_DIR,LOG_DIR=$LOG_DIR,GPU_PROFILE=$GPU_PROFILE,PROJECT_DIR=$PROJECT_DIR"
        "${PROFILE_FLAGS[@]}"
    )
    if [[ -n "$PREV_JOB_ID" ]]; then
        flags+=("--dependency=afterany:$PREV_JOB_ID")
    fi

    if ! out=$("$SBATCH" "${flags[@]}" "$SLURM_SCRIPT" 2>&1); then
        echo "Error submitting $chunk: $out" >&2
        exit 1
    fi
    job_id=$(grep -oE '[0-9]+' <<< "$out" | tail -n 1 || true)
    if [[ -z "$job_id" ]]; then
        echo "Error: could not read job ID from sbatch output: $out" >&2
        exit 1
    fi
    echo "Submitted $(basename "$chunk") ($count tasks) -> job $job_id"
    SUBMITTED+=("$job_id")
    PREV_JOB_ID=$job_id
done

echo "=== Submission complete ==="
echo "Pending jobs submitted: $n_pending in ${#SUBMITTED[@]} array(s): ${SUBMITTED[*]}"
echo "Monitor with: squeue -u \$USER    Cancel with: scancel ${SUBMITTED[*]}"
