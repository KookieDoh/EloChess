#!/bin/bash
# Theme + Elo SFT (the same inputs as the authors) on a single-GPU AWS EC2 instance. Same as elo_sft_aws.sh except for
# --conditioning theme_elo, the run name, and defaults for a 24 GB GPU (e.g. A10G).
#
# Usage, on the instance (inside tmux, so it survives SSH disconnects):
#   tmux new -s train
#   bash src/scripts/training/theme_elo_sft_aws.sh
#   (detach with Ctrl+b then d; reattach with: tmux attach -t train)
#
# Any setting below can be overridden from the environment, e.g.:
#   GRAD_ACCUM_STEPS=16 bash src/scripts/training/theme_elo_sft_aws.sh
#
# Resumes automatically from the newest checkpoint in src/runs/supervised/$RUN_NAME, so the same command
# continues a run after a stop/start or a Spot interruption. On resume, n_steps, batch size, predict_moves, etc.
# come from the checkpoint, not from the settings here. Use a new RUN_NAME to change them.
#
# Spot only: to restart training automatically when a stopped instance comes back, add this with `crontab -e`:
#   @reboot cd ~/EloChess && bash src/scripts/training/theme_elo_sft_aws.sh >> ~/train_reboot.log 2>&1
set -uo pipefail

RUN_NAME="${RUN_NAME:-theme_elo_sft}"
DATASET_DIR="${DATASET_DIR:-with_best_move_sft}"
N_STEPS="${N_STEPS:-200000}"            # keep the same as the Colab/Delta runs and the theme baseline
SAVE_INTERVAL="${SAVE_INTERVAL:-10000}" # each checkpoint is ~3 GB (weights + AdamW state)
BATCH_SIZE="${BATCH_SIZE:-1024}"        # effective batch size
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-8}" # micro-batch = BATCH_SIZE / GRAD_ACCUM_STEPS; raise to 16 on out-of-memory
LR="${LR:-3e-4}"
COND_DROP="${COND_DROP:-0.1}"
N_EVAL_POSITIONS="${N_EVAL_POSITIONS:-2000}"
EVAL_INTERVAL="${EVAL_INTERVAL:-20000}"
LOG_FILE="${LOG_FILE:-$HOME/train_${RUN_NAME}.log}"

# Repo root = three levels up from this script (src/scripts/training/)
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO_ROOT"

# Python environment: the Deep Learning AMI ships a venv at /opt/pytorch; fall back to whatever python is active.
if [ -f /opt/pytorch/bin/activate ]; then
    source /opt/pytorch/bin/activate
fi

# ---- Pre-flight checks ----
fail() { echo "ERROR: $*" >&2; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || fail "no GPU visible (nvidia-smi failed)"
python -c "import torch; assert torch.cuda.is_available()" || fail "PyTorch can't see the GPU"
python -c "import chess, pandas, sklearn, tensorboard" 2>/dev/null \
    || fail "missing packages: pip install chess pandas pyarrow scikit-learn tensorboard pyyaml joblib"
for f in trainset.pt testset.pt; do
    [ -f "src/dataset/$DATASET_DIR/$f" ] || fail "src/dataset/$DATASET_DIR/$f not found: upload the dataset first"
done
[ -x Stockfish/src/stockfish ] \
    || fail "Stockfish/src/stockfish not found: sudo apt-get install -y stockfish && mkdir -p Stockfish/src && ln -sf /usr/games/stockfish Stockfish/src/stockfish"

# ---- Resume from the newest checkpoint, if any ----
RUN_DIR="src/runs/supervised/$RUN_NAME"
LATEST="$(ls "$RUN_DIR"/model_*.pt 2>/dev/null | sort | tail -1)"
RESUME_ARGS=()
if [ -n "$LATEST" ]; then
    RESUME_ARGS=(--checkpoint_name "$(basename "$LATEST")")
    echo "Resuming from $LATEST"
else
    echo "No checkpoint in $RUN_DIR: starting a fresh run"
fi

# Number of Stockfish engines used for puzzle evaluation (the script reads this Slurm variable)
export SLURM_CPUS_PER_GPU="${SLURM_CPUS_PER_GPU:-$(nproc)}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "$(date) | run=$RUN_NAME steps=$N_STEPS batch=$BATCH_SIZE accum=$GRAD_ACCUM_STEPS | log: $LOG_FILE" | tee -a "$LOG_FILE"
python src/scripts/training/elo_sft_training.py \
    --run_name "$RUN_NAME" --conditioning theme_elo --dataset_dir "$DATASET_DIR" --predict_moves "${RESUME_ARGS[@]}" \
    --n_steps "$N_STEPS" --save_interval "$SAVE_INTERVAL" --batch_size "$BATCH_SIZE" \
    --grad_accum_steps "$GRAD_ACCUM_STEPS" --lr "$LR" --cond_drop "$COND_DROP" \
    --n_evaluation_positions "$N_EVAL_POSITIONS" --evaluation_interval "$EVAL_INTERVAL" \
    2>&1 | tee -a "$LOG_FILE"
exit "${PIPESTATUS[0]}"
