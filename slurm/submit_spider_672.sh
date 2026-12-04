#!/bin/bash
# Submit the SPIDER-skin 672 crop extraction as a chain:
#   stage (1 job) -> stitch (array of N_SHARDS) -> finalize (1 job)
# Each step starts only if the previous one succeeded (afterok).
#
# Run on the login node from the code checkout:
#   bash slurm/submit_spider_672.sh <conda_env> [n_shards]

set -euo pipefail
CONDA_ENV=${1:?usage: submit_spider_672.sh <conda_env> [n_shards]}
N_SHARDS=${2:-50}

cd "$(dirname "$0")/.."
set -a; source paths.env; set +a
LOGS="$HPC_SPIDER_TILES/logs"
mkdir -p "$LOGS"

S=slurm/spider_672.sbatch

stage=$(sbatch --parsable --job-name=spider_stage --mem=16G --time=02:00:00 \
  --output="$LOGS/%x_%j.out" --error="$LOGS/%x_%j.err" \
  --export=ALL,MODE=stage,CONDA_ENV="$CONDA_ENV" "$S")

stitch=$(sbatch --parsable --job-name=spider_stitch --mem=6G --time=01:00:00 \
  --array=0-$((N_SHARDS - 1)) --dependency=afterok:"$stage" \
  --output="$LOGS/%x_%A_%a.out" --error="$LOGS/%x_%A_%a.err" \
  --export=ALL,MODE=stitch,N_SHARDS="$N_SHARDS",CONDA_ENV="$CONDA_ENV" "$S")

final=$(sbatch --parsable --job-name=spider_finalize --mem=6G --time=01:00:00 \
  --dependency=afterok:"$stitch" \
  --output="$LOGS/%x_%j.out" --error="$LOGS/%x_%j.err" \
  --export=ALL,MODE=finalize,CONDA_ENV="$CONDA_ENV" "$S")

echo "stage=$stage stitch=$stitch finalize=$final"
