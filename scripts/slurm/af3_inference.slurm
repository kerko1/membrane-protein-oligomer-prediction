#!/usr/bin/env bash
#SBATCH --job-name=af3_inference
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=24:00:00
#
# AlphaFold 3 inference (structure prediction) for one job per array task.
# Normally submitted by scripts/submit_inference.sh, which sets everything below.
#
# Environment:
#   JOBLIST      text file; line N = job for array task N, either "name" or "name:dir"
#                (input file is <dir>/<name>.json)                              (required)
#   BATCH_DIR    input directory for lines without ":dir"
#   OUTPUT_DIR   AF3 output directory          (default: $PROJECT_DIR/data/inference_runs)
#   LOG_DIR      where per-task logs and manifest.csv go  (default: $PROJECT_DIR/inference_logs)
#   GPU_PROFILE  how to make AF3 run on the cluster's GPUs:
#       unified_memory (default) - for the 48 GB card (quad-6) and large jobs: lets JAX spill
#                   GPU allocations into host RAM, plus triton flash attention.
#                   Validated on 4a82_6 (3468 tokens), which otherwise failed with
#                   RESOURCE_EXHAUSTED at 52.6 GB. Flash attention alone does not fix it.
#       ptxas_xla - for the Blackwell card (quad-5) and for jobs <= ~2200 tokens on quad-5/6:
#                   bind-mounts a newer ptxas into the container and uses XLA attention.
#   CACHE_DIR    JAX compilation cache (default: $PROJECT_DIR/jax_compilation_cache_<host>;
#                compiled kernels are not portable between GPU architectures)
#   PROJECT_DIR, AF3_IMAGE, AF3_SCRIPT, AF3_WEIGHTS, BIND_PATHS, NEWPTXAS
set -uo pipefail

PROJECT_DIR=${PROJECT_DIR:-/bigdisk/users/kornel/holigomers}
AF3_IMAGE=${AF3_IMAGE:-$PROJECT_DIR/af3_kosinski.sif}
AF3_SCRIPT=${AF3_SCRIPT:-/app/AlphaPulldown/alphafold3/run_alphafold.py}
AF3_WEIGHTS=${AF3_WEIGHTS:-$PROJECT_DIR/weights}
BIND_PATHS=${BIND_PATHS:-/bigdisk:/bigdisk}
NEWPTXAS=${NEWPTXAS:-$PROJECT_DIR/newer_ptxas/extracted/nvidia/cuda_nvcc/bin/ptxas}
CONTAINER_PTXAS=/opt/venv/lib/python3.12/site-packages/nvidia/cuda_nvcc/bin/ptxas
OUTPUT_DIR=${OUTPUT_DIR:-$PROJECT_DIR/data/inference_runs}
LOG_DIR=${LOG_DIR:-$PROJECT_DIR/inference_logs}
GPU_PROFILE=${GPU_PROFILE:-unified_memory}
: "${JOBLIST:?JOBLIST must be set}"

TASK_ID=${SLURM_ARRAY_TASK_ID:?must run as a SLURM array task}
LINE=$(sed -n "${TASK_ID}p" "$JOBLIST")
if [[ -z "$LINE" ]]; then
    echo "No job for array task $TASK_ID"
    exit 0
fi
JOB_NAME=${LINE%%:*}
if [[ "$LINE" == *:* ]]; then
    JOB_DIR=${LINE#*:}
else
    JOB_DIR=${BATCH_DIR:?BATCH_DIR must be set when JOBLIST lines have no directory}
fi
INPUT_PATH="$JOB_DIR/$JOB_NAME.json"

GPU_NODE=$(hostname)
CACHE_DIR=${CACHE_DIR:-$PROJECT_DIR/jax_compilation_cache_${GPU_NODE}}
mkdir -p "$LOG_DIR" "$CACHE_DIR"
TASK_LOG="$LOG_DIR/${SLURM_JOB_ID:-local}_${TASK_ID}.log"

SINGULARITY_ARGS=(--nv --bind "$BIND_PATHS")
AF3_ARGS=(
    --json_path="$INPUT_PATH"
    --model_dir="$AF3_WEIGHTS"
    --output_dir="$OUTPUT_DIR"
    --run_data_pipeline=false
    --run_inference=true
    --jax_compilation_cache_dir="$CACHE_DIR"
)
case $GPU_PROFILE in
    unified_memory)
        # Do not also set XLA_PYTHON_CLIENT_MEM_FRACTION: JAX treats the combination as fatal.
        export SINGULARITYENV_TF_FORCE_UNIFIED_MEMORY=true
        export SINGULARITYENV_XLA_PYTHON_CLIENT_PREALLOCATE=false
        export SINGULARITYENV_XLA_CLIENT_MEM_FRACTION=3.2
        AF3_ARGS+=(--flash_attention_implementation=triton)
        ;;
    ptxas_xla)
        SINGULARITY_ARGS+=(--bind "$NEWPTXAS:$CONTAINER_PTXAS")
        AF3_ARGS+=(--flash_attention_implementation=xla)
        ;;
    *)
        echo "Unknown GPU_PROFILE: $GPU_PROFILE" >&2
        exit 2
        ;;
esac

START_TIME=$(date '+%Y-%m-%d %H:%M:%S')
echo "[$START_TIME] Starting $JOB_NAME on $GPU_NODE ($GPU_PROFILE)" >> "$TASK_LOG"

singularity exec "${SINGULARITY_ARGS[@]}" "$AF3_IMAGE" python "$AF3_SCRIPT" "${AF3_ARGS[@]}"
EXIT_CODE=$?

END_TIME=$(date '+%Y-%m-%d %H:%M:%S')
DURATION=$(( $(date -d "$END_TIME" +%s) - $(date -d "$START_TIME" +%s) ))
if [[ $EXIT_CODE -eq 0 ]]; then
    STATUS=SUCCESS
else
    STATUS=FAILED
fi
echo "[$END_TIME] $STATUS: $JOB_NAME (exit $EXIT_CODE) after ${DURATION}s" >> "$TASK_LOG"

# Append to the shared manifest under an exclusive lock (many tasks finish concurrently).
MANIFEST_FILE="$LOG_DIR/manifest.csv"
(
    flock -x 200
    [[ -s "$MANIFEST_FILE" ]] || echo "job_name,task_id,gpu_node,status,start_time,end_time,duration_seconds" > "$MANIFEST_FILE"
    echo "$JOB_NAME,$TASK_ID,$GPU_NODE,$STATUS,$START_TIME,$END_TIME,$DURATION" >> "$MANIFEST_FILE"
) 200>"$MANIFEST_FILE.lock"

exit $EXIT_CODE
