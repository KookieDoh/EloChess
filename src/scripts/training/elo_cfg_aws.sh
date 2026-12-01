#!/bin/bash
# NOTE: THIS IS NOT NEEDED IF elo_sft_aws.sh WAS RUN WITH cond_drop NONZERO, IF THIS IS THE CASE THEN
# THIS TRAINING SCRIPT IS REDUNDANT

# Train an Elo-only model with conditioning dropout for CFG on one EC2 GPU.
# Start from scratch in a new run directory; resume the newest checkpoint otherwise.
#
# Usage, on the instance (inside tmux, so it survives SSH disconnects):
#   tmux new -s train
#   bash src/scripts/training/elo_cfg_aws.sh
#   (detach with Ctrl+b then d; reattach with: tmux attach -t train)
#
# Any setting below can be overridden from the environment, e.g.:
#   GRAD_ACCUM_STEPS=16 bash src/scripts/training/elo_cfg_aws.sh
#
# Resumes automatically from the newest checkpoint in src/runs/supervised/$RUN_NAME, so the same command
# continues an interrupted run. On resume, n_steps, batch size, predict_moves, etc.
# come from the checkpoint, not from the settings here. Use a new RUN_NAME to change them.
#
# This script does not stop or terminate EC2. Download and verify your results,
# then terminate the instance manually in the AWS console, including after a failure.
set -uo pipefail

RUN_NAME="${RUN_NAME:-elo_cfg}"
DATASET_DIR="${DATASET_DIR:-with_best_move_sft}"
N_STEPS="${N_STEPS:-200000}"            # keep the same as the Colab/Delta runs and the theme baseline
SAVE_INTERVAL="${SAVE_INTERVAL:-25000}" # each checkpoint is ~3 GB (weights + AdamW state)
BATCH_SIZE="${BATCH_SIZE:-1024}"        # effective batch size
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-8}" # micro-batch = 128 by default; raise accumulation if needed
LR="${LR:-3e-4}"
COND_DROP="${COND_DROP:-0.1}"
N_EVAL_POSITIONS="${N_EVAL_POSITIONS:-2000}"
EVAL_INTERVAL="${EVAL_INTERVAL:-20000}"
VALIDATION_BATCH_SIZE="${VALIDATION_BATCH_SIZE:-128}"
GENERATION_BATCH_SIZE="${GENERATION_BATCH_SIZE:-32}"
SKIP_INITIAL_EVAL="${SKIP_INITIAL_EVAL:-1}"
PYTHON="${PYTHON:-python}"

# Repo root = three levels up from this script (src/scripts/training/)
fail() { echo "ERROR: $*" >&2; exit 1; }
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)" || exit 1
cd "$REPO_ROOT" || fail "cannot enter repository: $REPO_ROOT"

[[ "$RUN_NAME" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || fail "RUN_NAME must be a simple directory name"
for setting in N_STEPS SAVE_INTERVAL BATCH_SIZE GRAD_ACCUM_STEPS VALIDATION_BATCH_SIZE GENERATION_BATCH_SIZE EVAL_INTERVAL; do
    [[ "${!setting}" =~ ^[1-9][0-9]*$ ]] || fail "$setting must be a positive integer"
done
[[ "$N_EVAL_POSITIONS" =~ ^(0|[1-9][0-9]*)$ ]] || fail "N_EVAL_POSITIONS must be a nonnegative integer"
[[ "$SKIP_INITIAL_EVAL" =~ ^[01]$ ]] || fail "SKIP_INITIAL_EVAL must be 0 or 1"
(( BATCH_SIZE % GRAD_ACCUM_STEPS == 0 )) || fail "BATCH_SIZE must be divisible by GRAD_ACCUM_STEPS"

RUN_DIR="src/runs/supervised/$RUN_NAME"
LOG_FILE="${LOG_FILE:-$RUN_DIR/train.log}"
mkdir -p "$RUN_DIR" "$(dirname "$LOG_FILE")" || fail "cannot create output directory"
touch "$LOG_FILE" || fail "cannot write log: $LOG_FILE"

# Python environment: the Deep Learning AMI ships a venv at /opt/pytorch; fall back to whatever python is active.
if [ "$PYTHON" = python ] && [ -z "${VIRTUAL_ENV:-}" ] && [ -z "${CONDA_PREFIX:-}" ] && [ -f /opt/pytorch/bin/activate ]; then
    source /opt/pytorch/bin/activate
fi

# ---- Pre-flight checks ----
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || fail "no GPU visible (nvidia-smi failed)"
"$PYTHON" -c "import torch; assert torch.cuda.is_available()" || fail "PyTorch can't see the GPU"
"$PYTHON" -c "import chess, pandas, sklearn, tensorboard, yaml, joblib" 2>/dev/null \
    || fail "missing packages in $PYTHON: chess pandas scikit-learn tensorboard pyyaml joblib"
for f in trainset.pt testset.pt; do
    [ -f "src/dataset/$DATASET_DIR/$f" ] || fail "src/dataset/$DATASET_DIR/$f not found: upload the dataset first"
done
if [ "$N_EVAL_POSITIONS" -gt 0 ]; then
    [ -x Stockfish/src/stockfish ] \
        || fail "Stockfish/src/stockfish missing; install Stockfish and link its executable there"
fi

# ---- Resume from the newest checkpoint, if any ----
shopt -s nullglob
LATEST=""
LATEST_STEP=-1
for checkpoint in "$RUN_DIR"/model_*.pt; do
    [[ "$(basename "$checkpoint")" =~ ^model_[0-9]+\.pt$ ]] || continue
    checkpoint_step="${checkpoint##*/model_}"
    checkpoint_step="${checkpoint_step%.pt}"
    checkpoint_step=$((10#$checkpoint_step))
    if [ "$checkpoint_step" -gt "$LATEST_STEP" ]; then
        LATEST="$checkpoint"
        LATEST_STEP="$checkpoint_step"
    fi
done
EXTRA_ARGS=(--require_cfg --validation_batch_size "$VALIDATION_BATCH_SIZE" --generation_batch_size "$GENERATION_BATCH_SIZE")
if [ -n "$LATEST" ]; then
    EXTRA_ARGS+=(--checkpoint_name "$(basename "$LATEST")")
    echo "Resuming from $LATEST"
else
    echo "No checkpoint in $RUN_DIR: starting a fresh run"
fi
if [ "$SKIP_INITIAL_EVAL" = 1 ]; then EXTRA_ARGS+=(--skip_initial_eval); fi

# Number of Stockfish engines used for puzzle evaluation (the script reads this Slurm variable)
export SLURM_CPUS_PER_GPU="${SLURM_CPUS_PER_GPU:-$(nproc)}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "$(date) | run=$RUN_NAME steps=$N_STEPS batch=$BATCH_SIZE accum=$GRAD_ACCUM_STEPS val_batch=$VALIDATION_BATCH_SIZE gen_batch=$GENERATION_BATCH_SIZE | log: $LOG_FILE" | tee -a "$LOG_FILE"
"$PYTHON" src/scripts/training/elo_sft_training.py \
    --run_name "$RUN_NAME" --dataset_dir "$DATASET_DIR" --predict_moves \
    --n_steps "$N_STEPS" --save_interval "$SAVE_INTERVAL" --batch_size "$BATCH_SIZE" \
    --grad_accum_steps "$GRAD_ACCUM_STEPS" --lr "$LR" --cond_drop "$COND_DROP" \
    --n_evaluation_positions "$N_EVAL_POSITIONS" --evaluation_interval "$EVAL_INTERVAL" \
    "${EXTRA_ARGS[@]}" \
    2>&1 | tee -a "$LOG_FILE"
RUN_STATUS=("${PIPESTATUS[@]}")
echo "Training command finished (exit ${RUN_STATUS[0]}). EC2 is still running. Download results and terminate it manually."
if [ "${RUN_STATUS[0]}" -ne 0 ]; then exit "${RUN_STATUS[0]}"; fi
exit "${RUN_STATUS[1]}"
