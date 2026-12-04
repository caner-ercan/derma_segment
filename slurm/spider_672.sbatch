#!/bin/bash -l
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#
# One step of the SPIDER-skin 672 crop extraction: MODE=stage|stitch|finalize.
# Do not submit by hand; use slurm/submit_spider_672.sh, which sets the job
# name, resources, logs, array range and dependencies for each step.

set -euo pipefail

CODE=${SLURM_SUBMIT_DIR:?submit from the code checkout}
set -a; source "$CODE/paths.env"; set +a

STAGE="$HPC_SCRATCH/spider_stage"
export TMPDIR="$HPC_SCRATCH/tmp_${SLURM_JOB_ID}"
mkdir -p "$TMPDIR" "$HPC_SPIDER_TILES"
trap 'rm -rf "$TMPDIR"' EXIT

module load miniforge3
eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV:?pass CONDA_ENV via --export}"

PY="python -u $CODE/src/extract_spider_672.py"
echo "host $(hostname)  job ${SLURM_JOB_ID}  task ${SLURM_ARRAY_TASK_ID:-none}  mode ${MODE}  start $(date)"

case "${MODE:?}" in
  stage)
    $PY stage --spider-dir "$HPC_SPIDER" --stage-dir "$STAGE" ;;
  stitch)
    $PY stitch --stage-dir "$STAGE" --out-dir "$HPC_SPIDER_TILES" \
      --shard "$SLURM_ARRAY_TASK_ID" --n-shards "${N_SHARDS:?}" ;;
  finalize)
    $PY finalize --stage-dir "$STAGE" --out-dir "$HPC_SPIDER_TILES" ;;
  *)
    echo "unknown MODE=$MODE" >&2; exit 2 ;;
esac

echo "end $(date)"
