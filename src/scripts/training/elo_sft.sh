#!/bin/bash
#SBATCH --job-name=elo_sft
#SBATCH --account=bjop-delta-gpu
# One 4x A100 node (the training script is single-node only, so 4 GPUs is the maximum here)
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=4
#SBATCH --gpus=4
# 4 x 16 = 64 cores: check with `sinfo -N -p gpuA100x4 -o "%N %c"` and lower it if nodes have fewer.
# It is also the number of Stockfish engines each rank uses for puzzle evaluation.
#SBATCH --cpus-per-gpu=16
#SBATCH --mem=0
#SBATCH --time=48:00:00
# The logs folder must exist before submitting: mkdir -p /work/hdd/bjop/$USER/elo_chess/logs
#SBATCH --output=/work/hdd/bjop/%u/elo_chess/logs/%x-%j.out

# Submit from the repo root: sbatch src/scripts/training/elo_sft.sh
# The training script is single-node only (it uses SLURM_PROCID as the local GPU index).
#
# 48h is the partition limit. To continue after a timeout, set RESUME to the newest checkpoint in
# /work/hdd/bjop/$USER/elo_chess/runs/supervised/$RUN_NAME and resubmit. On resume, the config
# (n_steps, batch size, predict_moves, ...) comes from the checkpoint.
set -euo pipefail

RUN_NAME=elo_only_sft
N_STEPS=200000           # set from your measured throughput and GPU-hour budget; use the same for the theme baseline
SAVE_INTERVAL=10000      # checkpoints are ~3 GB each on the shared course quota: delete old ones
RESUME=""                # e.g. RESUME="--checkpoint_name model_0100000.pt"
# Batch 1024 is split over 4 GPUs (256 each). If that runs out of memory on 40 GB A100s, set 2 (same effective batch).
GRAD_ACCUM_STEPS=1

module load pytorch-conda
eval "$(conda shell.bash hook)"
conda activate ~/envs/delta-env

cd "$SLURM_SUBMIT_DIR"
srun python src/scripts/training/elo_sft_training.py --distributed \
    --run_name "$RUN_NAME" --dataset_dir with_best_move_sft --predict_moves \
    --n_steps "$N_STEPS" --save_interval "$SAVE_INTERVAL" --grad_accum_steps "$GRAD_ACCUM_STEPS" $RESUME
