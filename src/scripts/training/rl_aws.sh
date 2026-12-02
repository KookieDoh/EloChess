#!/bin/bash
# Elo RL (train_rl_ddpo_elo.py) on a single-GPU AWS EC2 instance, with the same settings as colab_rl.ipynb.
#
# Usage, on the instance (inside tmux, so it survives SSH disconnects):
#   tmux new -s rl
#   bash src/scripts/training/rl_aws.sh
#   (detach with Ctrl+b then d; reattach with: tmux attach -t rl)
#
# The defaults run a 20-step timing test. Any setting below can be overridden from the environment, e.g.:
#   REF=src/runs/supervised/elo_only_sft/model_0050000.pt bash src/scripts/training/rl_aws.sh
#   TEST_NAME=_test N_STEPS=500 LAM_ELO=1 bash src/scripts/training/rl_aws.sh
#   LAM_ELO=0 TEST_NAME="" N_STEPS=2000 bash src/scripts/training/rl_aws.sh
#
# The starting model's type decides the run: an Elo-only model trains on the Elo reward, and a theme + Elo model
# must also match its themes. Use LAM_ELO=0 for a themes-only model.
#
# Run the same command again to continue from the newest checkpoint (saved every SAVE_PERIOD steps, ~3 GB each,
# and not deleted automatically). Resuming with different reward settings is refused: use a new TEST_NAME instead.
#
# Needs: Stockfish at Stockfish/src/stockfish, and PuzzleNet at $PUZZLENET_REPO:
#   git clone https://github.com/Aradevski170802/CHESS_PUzZLeS_RLG ~/PuzzleNet
#   git -C ~/PuzzleNet checkout 65edc7a5c11ba795f7835042da3845d9b3b43322
set -uo pipefail

REF="${REF:-src/runs/supervised/elo_only_sft/model_0200000.pt}"   # starting SFT model
LAM_ELO="${LAM_ELO:-2}"
TEST_NAME="${TEST_NAME-_timing}"       # "_timing" or "_test" for short tests, "" for main runs
N_STEPS="${N_STEPS:-20}"               # 20 for timing, 500 for λ tests, 2000 to start with for main runs
SAVE_PERIOD="${SAVE_PERIOD:-250}"
PPO_MINIBATCH="${PPO_MINIBATCH:-256}"  # lower this if the GPU runs out of memory (you can change it when resuming)
# Keep these the same for every run you compare (they match colab_rl.ipynb)
ELO_WIDTH="${ELO_WIDTH:-500}"
RATING_MIN="${RATING_MIN:-800}"
RATING_MAX="${RATING_MAX:-2200}"
SEED_BUFFER="${SEED_BUFFER:-src/dataset/rl_seed_buffer.json}"
BUFFER_ID="${BUFFER_ID:-c0df55e94a6e}"   # first 12 characters of the buffer's SHA-256
PUZZLENET_COMMIT="65edc7a5c11ba795f7835042da3845d9b3b43322"
export PUZZLENET_REPO="${PUZZLENET_REPO:-$HOME/PuzzleNet}"

# Repo root = three levels up from this script (src/scripts/training/)
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)" || exit 1
cd "$REPO_ROOT" || exit 1

# Python environment: use the active one, otherwise ~/venv or the Deep Learning AMI's environment
if [ -z "${VIRTUAL_ENV:-}" ] && [ -z "${CONDA_PREFIX:-}" ]; then
    for env_dir in "$HOME/venv" /opt/pytorch; do
        if [ -f "$env_dir/bin/activate" ]; then
            source "$env_dir/bin/activate"
            break
        fi
    done
fi

MODEL_DIR="$(basename "$(dirname "$REF")")"
RUN_NAME="${RUN_NAME:-rl_${MODEL_DIR}_lam${LAM_ELO}${TEST_NAME}_aws}"
RUN_DIR="src/runs/rl/$RUN_NAME"
LOG_FILE="${LOG_FILE:-$HOME/${RUN_NAME}.log}"

# ---- Pre-flight checks ----
fail() { echo "ERROR: $*" >&2; exit 1; }
if pgrep -f '[e]lo_sft_training.py|[s]upervised_training.py|[t]rain_rl_ddpo' > /dev/null; then
    fail "another training run is using this GPU (pgrep -af train shows it). Wait until it finishes"
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || fail "no GPU visible (nvidia-smi failed)"
python -c "import torch; assert torch.cuda.is_available()" || fail "PyTorch can't see the GPU"
python -c "import chess, rapidfuzz, pandas, sklearn, tensorboard" 2>/dev/null \
    || fail "missing packages: python -m pip install chess rapidfuzz pandas scikit-learn tensorboard"
[ -f "$REF" ] || fail "$REF not found: copy the SFT model there, or set REF"
[ -x Stockfish/src/stockfish ] \
    || fail "Stockfish/src/stockfish not found: sudo apt-get install -y stockfish && mkdir -p Stockfish/src && ln -sf /usr/games/stockfish Stockfish/src/stockfish"
[ "$(git -C "$PUZZLENET_REPO" rev-parse HEAD 2>/dev/null)" = "$PUZZLENET_COMMIT" ] \
    || fail "PuzzleNet isn't at $PUZZLENET_REPO on commit $PUZZLENET_COMMIT (see the clone commands at the top of this script)"
[ -f "$SEED_BUFFER" ] || fail "$SEED_BUFFER not found: git pull to get it"
got_id="$(sha256sum "$SEED_BUFFER" | cut -c1-12)"
[ "$got_id" = "$BUFFER_ID" ] || fail "$SEED_BUFFER has ID $got_id, not $BUFFER_ID: use the same buffer for every run you compare"
free_gb=$(( $(df -Pk . | awk 'NR==2 {print $4}') / 1024 / 1024 ))
[ "$free_gb" -ge 10 ] || fail "only $free_gb GB free on this disk: each checkpoint needs ~3 GB"

# ---- Resume from the newest checkpoint, if any ----
LATEST="$(ls "$RUN_DIR"/model_*.pt 2>/dev/null | sort | tail -1)"
RESUME_ARGS=()
if [ -n "$LATEST" ]; then
    steps_done=$(( 10#$(basename "$LATEST" .pt | sed 's/^model_//') ))
    if [ "$steps_done" -ge "$N_STEPS" ]; then
        echo "$RUN_NAME already has $steps_done steps. To train for longer, increase N_STEPS."
        exit 0
    fi
    RESUME_ARGS=(--checkpoint_model "$(basename "$LATEST")")
    echo "Continuing $RUN_NAME from step $steps_done"
else
    echo "Starting $RUN_NAME"
fi

# Without the Slurm variables, the script uses one Stockfish engine per CPU (minus 2)
unset SLURM_CPUS_PER_TASK SLURM_NTASKS SLURM_CPUS_PER_GPU
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "$(date) | run=$RUN_NAME ref=$REF lam=$LAM_ELO width=$ELO_WIDTH steps=$N_STEPS buffer=$got_id | log: $LOG_FILE" | tee -a "$LOG_FILE"
SESSION_LOG="$(mktemp)"
python -u src/scripts/training/train_rl_ddpo_elo.py \
    --run_name "$RUN_NAME" --reference_path "$REF" "${RESUME_ARGS[@]}" \
    --seed_buffer "$SEED_BUFFER" --rating_predictor puzzlenet \
    --lam_elo "$LAM_ELO" --elo_width "$ELO_WIDTH" --rating_min "$RATING_MIN" --rating_max "$RATING_MAX" \
    --batch_size 6 --group_size 16 --steps 64 --ppo_epochs 1 \
    --ppo_minibatch_size "$PPO_MINIBATCH" --lr 3e-5 --kl_coef 0.03 --entropy_coef 0.03 \
    --n_artificial 0 --sup_loss_coef 0.0 --condition_on_move \
    --save_period "$SAVE_PERIOD" --n_generations "$N_STEPS" \
    2>&1 | tee -a "$LOG_FILE" "$SESSION_LOG"
status="${PIPESTATUS[0]}"

# Average time per step, leaving out the first 5 steps of this session because they include compiling
grep -E '^step [0-9]+/[0-9]+ ' "$SESSION_LOG" | tail -n +6 | awk -F'|' '
    { split($3, t, " "); total += t[1]; n++ }
    END { if (n) printf "\nAverage: %.1f s per step | 500 steps: %.1f h | 2,000 steps: %.1f h (saving checkpoints is extra)\n",
                        total / n, total / n * 500 / 3600, total / n * 2000 / 3600 }' | tee -a "$LOG_FILE"
rm -f "$SESSION_LOG"
echo "EC2 is still running. Stop the instance if you're done with it."
exit "$status"
