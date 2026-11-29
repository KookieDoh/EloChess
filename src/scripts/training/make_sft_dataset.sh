#!/bin/bash
#SBATCH --job-name=make_sft_dataset
# No CPU allocation on this course account, so use one (cheap) A40: the job itself only uses the CPU and RAM
#SBATCH --account=bjop-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96g
#SBATCH --time=03:00:00
# The logs folder must exist before submitting: mkdir -p /work/hdd/bjop/$USER/elo_chess/logs
#SBATCH --output=/work/hdd/bjop/%u/elo_chess/logs/%x-%j.out

# Submit from the repo root: sbatch src/scripts/training/make_sft_dataset.sh
# Needs the Lichess snapshot in data/lichess_puzzles_2026-01-05 (download it on the login node first).
set -euo pipefail

module load pytorch-conda
eval "$(conda shell.bash hook)"
conda activate ~/envs/delta-env

cd "$SLURM_SUBMIT_DIR"
python make_sft_dataset.py --out_dir with_best_move_sft --n_test 50000
