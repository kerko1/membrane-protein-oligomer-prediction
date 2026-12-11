#!/usr/bin/env bash
#SBATCH --job-name=af3_msa
#SBATCH --partition=rall
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=62G
#SBATCH --time=24:00:00
#SBATCH --output=logs/af3_msa_%A_%a.out
#SBATCH --error=logs/af3_msa_%A_%a.err
#
# AlphaFold 3 data pipeline (MSA + template search) for one chain per array task.
# Submitted by scripts/submit_msa.sh; do not call directly unless you set LIST_FILE.
#
# Environment:
#   LIST_FILE     text file, line N = JSON file name for array task N   (required)
#   INPUT_DIR     directory holding those JSON files    (default: $PROJECT_DIR/data/msa_inputs)
#   OUTPUT_DIR    AF3 output directory                  (default: $PROJECT_DIR/data/msa_runs)
#   PROJECT_DIR, AF3_IMAGE, AF3_SCRIPT, AF3_WEIGHTS, AF3_DB_DIR, BIND_PATHS   see below
set -uo pipefail

PROJECT_DIR=${PROJECT_DIR:-/bigdisk/users/kornel/holigomers}
AF3_IMAGE=${AF3_IMAGE:-$PROJECT_DIR/af3_kosinski.sif}
AF3_SCRIPT=${AF3_SCRIPT:-/app/AlphaPulldown/alphafold3/run_alphafold.py}
AF3_WEIGHTS=${AF3_WEIGHTS:-$PROJECT_DIR/weights}
AF3_DB_DIR=${AF3_DB_DIR:-/bigdisk/programs/alphafold/databases_v3/databases}
BIND_PATHS=${BIND_PATHS:-/bigdisk:/bigdisk}
INPUT_DIR=${INPUT_DIR:-$PROJECT_DIR/data/msa_inputs}
OUTPUT_DIR=${OUTPUT_DIR:-$PROJECT_DIR/data/msa_runs}
: "${LIST_FILE:?LIST_FILE must be set}"

# Stagger start-up so many array tasks do not hit the shared databases at once.
sleep $((RANDOM % 120))

INPUT_FILE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$LIST_FILE")
if [[ -z "$INPUT_FILE" ]]; then
    echo "No input for array task $SLURM_ARRAY_TASK_ID"
    exit 0
fi
echo "Array task $SLURM_ARRAY_TASK_ID: $INPUT_FILE"

singularity exec \
    --bind "$BIND_PATHS" \
    "$AF3_IMAGE" \
    python "$AF3_SCRIPT" \
    --json_path="$INPUT_DIR/$INPUT_FILE" \
    --model_dir="$AF3_WEIGHTS" \
    --db_dir="$AF3_DB_DIR" \
    --output_dir="$OUTPUT_DIR" \
    --run_inference=false
