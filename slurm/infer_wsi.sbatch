#!/bin/bash -l
#SBATCH --job-name=infer_wsi
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --array=0-423%100
#SBATCH --output=/work/FAC/FBM/DBC/mrapsoma/prometex/cercan/projects/dermatopathology/predictions/logs/%x_%A_%a.out
#SBATCH --error=/work/FAC/FBM/DBC/mrapsoma/prometex/cercan/projects/dermatopathology/predictions/logs/%x_%A_%a.err
#
# Whole-slide inference (Arm A, 512 px) -> QuPath GeoJSON, one array task per MRXS.
# Slide order: python src/infer_wsi.py --list   (424 slides -> indices 0-423)
# Outputs: $HPC_PREDICTIONS/armA_beacon/<slide>{.geojson,_bounds.geojson,_ome.geojson,.json,_qc.jpg,_classmap.png}
#
# Submit from the code checkout:
#   mkdir -p /work/FAC/FBM/DBC/mrapsoma/prometex/cercan/projects/dermatopathology/predictions/logs
#   sbatch --export=ALL,CONDA_ENV=derma_segment --array=0 slurm/infer_wsi.sbatch   # one slide first
#   sbatch --export=ALL,CONDA_ENV=derma_segment slurm/infer_wsi.sbatch             # all (done slides skipped)

set -euo pipefail
CODE=${SLURM_SUBMIT_DIR:?submit from the code checkout}
set -a; source "$CODE/paths.env"; set +a
export TMPDIR="$HPC_SCRATCH/tmp_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"
mkdir -p "$TMPDIR"
trap 'rm -rf "$TMPDIR"' EXIT
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

module load miniforge3
eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV:?pass CONDA_ENV via --export}"

echo "host $(hostname)  job ${SLURM_JOB_ID}  task ${SLURM_ARRAY_TASK_ID}  start $(date)"
python -u "$CODE/src/infer_wsi.py" --slide-index "$SLURM_ARRAY_TASK_ID" --skip-done "$@"
echo "end $(date)"
