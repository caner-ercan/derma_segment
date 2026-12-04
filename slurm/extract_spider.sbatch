#!/bin/bash -l
#SBATCH --job-name=spider_672
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=/work/FAC/FBM/DBC/mrapsoma/prometex/cercan/projects/dermatopathology/data/spider_672/logs/%x_%j.out
#SBATCH --error=/work/FAC/FBM/DBC/mrapsoma/prometex/cercan/projects/dermatopathology/data/spider_672/logs/%x_%j.err
#
# One sequential pass over spider-skin.tar.00..47 -> 672x672 crops of the kept classes.
# Needs only Python + Pillow.
#
# Submit from the code checkout ($HPC_CODE):
#   mkdir -p /work/FAC/FBM/DBC/mrapsoma/prometex/cercan/projects/dermatopathology/data/spider_672/logs
#   sbatch --export=ALL,CONDA_ENV=<env> slurm/extract_spider.sbatch

set -euo pipefail

CODE=${SLURM_SUBMIT_DIR:?submit from the code checkout}
set -a; source "$CODE/paths.env"; set +a

STAGE="$HPC_SCRATCH/spider_stage_${SLURM_JOB_ID}"
export TMPDIR="$HPC_SCRATCH/tmp_${SLURM_JOB_ID}"
mkdir -p "$TMPDIR" "$HPC_SPIDER_TILES"
trap 'rm -rf "$TMPDIR"' EXIT

module load miniforge3
eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV:?pass CONDA_ENV via --export}"

echo "host $(hostname)  job $SLURM_JOB_ID  start $(date)"
echo "in    $HPC_SPIDER"
echo "out   $HPC_SPIDER_TILES"
echo "stage $STAGE"
python -c "import PIL, sys; print('python', sys.version.split()[0], 'Pillow', PIL.__version__)"

python -u "$CODE/src/extract_spider_672.py" \
  --spider-dir "$HPC_SPIDER" \
  --out-dir "$HPC_SPIDER_TILES" \
  --stage-dir "$STAGE"

echo "end $(date)"
