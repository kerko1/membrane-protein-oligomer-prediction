#!/usr/bin/env bash
#SBATCH --job-name=preprocess
#SBATCH --output=logs/preprocess_%j.log
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#
# Data preparation, steps 1-4 of the pipeline (see docs/pipeline.md):
#   PDBTM XML -> homo-oligomer FASTA -> CD-HIT 40% -> refilled FASTA -> AF3 MSA inputs
#
# Submit from the project directory (the one containing data/ and logs/):
#   mkdir -p logs && sbatch /path/to/homo-oligomers/scripts/slurm/preprocess.slurm
#
# Environment (all optional):
#   HOMO_OLIGOMERS_DIR  path of this repository   (default: $SLURM_SUBMIT_DIR/homo-oligomers)
#   CONTAINER       Singularity image with python3, homo-oligomers and cd-hit installed.
#                   Leave empty to run on the host instead.  (default: homooligomers.sif)
#   XML, PARSED_FASTA, REDUN_FILTERED, REFILLED, MSA_INPUTS   input/output paths
set -euo pipefail

HOMO_OLIGOMERS_DIR=${HOMO_OLIGOMERS_DIR:-${SLURM_SUBMIT_DIR:-.}/homo-oligomers}
CONTAINER=${CONTAINER-homooligomers.sif}

XML=${XML:-data/pdbtm.xml}
PARSED_FASTA=${PARSED_FASTA:-data/parsed.fasta}
REDUN_FILTERED=${REDUN_FILTERED:-data/redun_filtered.fasta}
REFILLED=${REFILLED:-data/refill.fasta}
MSA_INPUTS=${MSA_INPUTS:-data/msa_inputs}

mkdir -p logs "$MSA_INPUTS"

PIPELINE="
set -euo pipefail
python3 -m homo_oligomers parse-pdbtm --no-progress '$XML' '$PARSED_FASTA'
bash '$HOMO_OLIGOMERS_DIR/scripts/run_cd_hit.sh' '$PARSED_FASTA' '$REDUN_FILTERED'
python3 -m homo_oligomers refill '$REDUN_FILTERED' '$PARSED_FASTA' '$REFILLED'
python3 -m homo_oligomers build-msa-json '$REFILLED' '$MSA_INPUTS'
"

if [[ -n "$CONTAINER" ]]; then
    singularity exec "$CONTAINER" /bin/bash -c "$PIPELINE"
else
    /bin/bash -c "$PIPELINE"
fi
