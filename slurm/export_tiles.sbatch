#!/bin/bash -l
#SBATCH --job-name=export_tiles
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --array=0-32
#SBATCH --output=/work/FAC/FBM/DBC/mrapsoma/prometex/cercan/projects/dermatopathology/data/tiles/logs/%x_%A_%a.out
#SBATCH --error=/work/FAC/FBM/DBC/mrapsoma/prometex/cercan/projects/dermatopathology/data/tiles/logs/%x_%A_%a.err
#
# One array task per annotated slide (33 non-empty geojsons -> indices 0-32).
# Slide order: python src/export_tiles.py --list
#
# Submit from the code checkout:
#   mkdir -p /work/FAC/FBM/DBC/mrapsoma/prometex/cercan/projects/dermatopathology/data/tiles/logs
#   sbatch --export=ALL,CONDA_ENV=derma_segment slurm/export_tiles.sbatch
#   (one slide first, to check alignment + qc.jpg:  add --array=0)

set -euo pipefail
CODE=${SLURM_SUBMIT_DIR:?submit from the code checkout}
set -a; source "$CODE/paths.env"; set +a
export TMPDIR="$HPC_SCRATCH/tmp_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT

module load miniforge3
eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV:?pass CONDA_ENV via --export}"

echo "host $(hostname)  job ${SLURM_JOB_ID}  task ${SLURM_ARRAY_TASK_ID}  start $(date)"
python -u "$CODE/src/export_tiles.py" --slide-index "$SLURM_ARRAY_TASK_ID"
echo "end $(date)"
