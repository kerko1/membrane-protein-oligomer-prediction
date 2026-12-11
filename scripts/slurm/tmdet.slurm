#!/usr/bin/env bash
#SBATCH --job-name=tmdet
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --output=logs/tmdet_%j.log
#
# Run TMDet on the rank 1-3 ipTM structures of every complete protein.
# Resumable: if the job hits the time limit, simply submit it again.
#
# Environment:
#   PROJECT_DIR   (default /bigdisk/users/kornel/holigomers)
#   TMDET_BIN     TMDet executable, symaxes build
#                 (default $PROJECT_DIR/tools/TmDet_symaxes/build/src/tmdet)
#   TMDET_ENV     TMDet .env file (default $PROJECT_DIR/data/tmdet_results/.env_cif_writable)
#   RANKS         ipTM ranks to process (default "1 2 3")
set -euo pipefail

PROJECT_DIR=${PROJECT_DIR:-/bigdisk/users/kornel/holigomers}
export TMDET_BIN=${TMDET_BIN:-$PROJECT_DIR/tools/TmDet_symaxes/build/src/tmdet}
export TMDET_ENV=${TMDET_ENV:-$PROJECT_DIR/data/tmdet_results/.env_cif_writable}
read -r -a RANKS <<< "${RANKS:-1 2 3}"

python3 -m homo_oligomers tmdet \
    "$PROJECT_DIR/data/inference_runs" \
    "$PROJECT_DIR/data/fasta/refill.fasta" \
    "$PROJECT_DIR/data/tmdet_results_by_rank" \
    --ranks "${RANKS[@]}"
