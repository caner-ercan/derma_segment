#!/bin/bash -l
#SBATCH --job-name=derma_train
#SBATCH --partition=gpu-l40
#SBATCH --gres=gpu:1
#SBATCH --gres-flags=enforce-binding
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/work/FAC/FBM/DBC/mrapsoma/prometex/cercan/projects/dermatopathology/runs/logs/%x_%j.out
#SBATCH --error=/work/FAC/FBM/DBC/mrapsoma/prometex/cercan/projects/dermatopathology/runs/logs/%x_%j.err
#
# GPU job for pretrain_spider.py or train_seg.py. Everything after the script
# name is passed to Python. Submit from the code checkout:
#
#   mkdir -p /work/FAC/FBM/DBC/mrapsoma/prometex/cercan/projects/dermatopathology/runs/logs
#   E=--export=ALL,CONDA_ENV=derma_segment
#   sbatch $E -J smoke_seg   slurm/train_gpu.sbatch src/train_seg.py --run-name smoke_seg --init beacon --smoke
#   sbatch $E -J spider_b0   slurm/train_gpu.sbatch src/pretrain_spider.py --run-name spider_b0
#   sbatch $E -J armA_beacon slurm/train_gpu.sbatch src/train_seg.py --run-name armA_beacon --init beacon
#   sbatch $E -J armB_spider slurm/train_gpu.sbatch src/train_seg.py --run-name armB_spider \
#          --init /work/FAC/FBM/DBC/mrapsoma/prometex/cercan/projects/dermatopathology/runs/spider_b0/spider_encoder_seg.h5

set -euo pipefail
CODE=${SLURM_SUBMIT_DIR:?submit from the code checkout}
set -a; source "$CODE/paths.env"; set +a
export TMPDIR="$HPC_SCRATCH/tmp_${SLURM_JOB_ID}"
mkdir -p "$TMPDIR" "$HF_HOME"
trap 'rm -rf "$TMPDIR"' EXIT

module load miniforge3
eval "$(conda shell.bash hook)"
conda activate "${CONDA_ENV:?pass CONDA_ENV via --export}"

SCRIPT=${1:?usage: train_gpu.sbatch <src/script.py> [args...]}
shift
echo "host $(hostname)  job ${SLURM_JOB_ID}  start $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -u "$CODE/$SCRIPT" "$@"
echo "end $(date)"
