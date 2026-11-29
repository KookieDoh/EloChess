#!/bin/bash
#SBATCH --job-name=elo_sft
#SBATCH --account=bjop-delta-gpu
#SBATCH --partition=gpuH200x8
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --gpus=8
# 8 x 16 = 128 cores: lower this if `sinfo -N -p gpuH200x8 -o "%N %c"` shows fewer cores per node.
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
N_STEPS=2000000          # set from your measured throughput and GPU-hour budget; use the same for the theme baseline
SAVE_INTERVAL=100000     # checkpoints are ~3 GB each on the shared course quota: delete old ones
RESUME=""                # e.g. RESUME="--checkpoint_name model_0100000.pt"

module load pytorch-conda
eval "$(conda shell.bash hook)"
conda activate ~/envs/delta-env

cd "$SLURM_SUBMIT_DIR"
srun python src/scripts/training/elo_sft_training.py --distributed \
    --run_name "$RUN_NAME" --dataset_dir with_best_move_sft --predict_moves \
    --n_steps "$N_STEPS" --save_interval "$SAVE_INTERVAL" $RESUME
