#!/bin/bash
# Generate positions with classifier-free guidance (CFG) on one EC2 GPU, then print the legal and unique rates.
# Only reads the checkpoint: this doesn't train anything, and it doesn't stop the instance.
#
# Usage, on the instance (inside tmux, so it survives SSH disconnects):
#   tmux new -s cfg
#   bash src/scripts/generation/generate_cfg_aws.sh
#   (detach with Ctrl+b then d; reattach with: tmux attach -t cfg)
#
# Any setting below can be overridden from the environment, e.g.:
#   TARGET_RATINGS="1200 1800 2400" SCALES="1.0 1.5 2.0 3.0" N_FENS=2000 bash src/scripts/generation/generate_cfg_aws.sh
#
# Run the same command again to skip finished files. If a run was interrupted, delete its unfinished CSV first
# (seeded runs can't be resumed).
set -uo pipefail

RUN_NAME="${RUN_NAME:-elo_only_sft}"
CHECKPOINT="${CHECKPOINT:-model_0050000.pt}"   # in src/runs/supervised/$RUN_NAME/
TARGET_RATINGS="${TARGET_RATINGS:-1800}"       # space-separated
SCALES="${SCALES:-1.0 1.5}"                    # space-separated guidance scales; 1.0 = no guidance
SEED="${SEED:-42}"
N_FENS="${N_FENS:-100}"                        # positions for each target rating and scale
BATCH_SIZE="${BATCH_SIZE:-50}"                 # lower this if the GPU runs out of memory
TEMPERATURE="${TEMPERATURE:-1.0}"
STEPS="${STEPS:-256}"
OUTPUT_DIR="${OUTPUT_DIR:-aws_cfg}"            # inside src/Generate_positions/

fail() { echo "ERROR: $*" >&2; exit 1; }

# Repo root = three levels up from this script (src/scripts/generation/)
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)" || exit 1
cd "$REPO_ROOT" || fail "cannot enter $REPO_ROOT"

# Python environment: use the active one, otherwise ~/venv or the Deep Learning AMI's environment
if [ -z "${VIRTUAL_ENV:-}" ] && [ -z "${CONDA_PREFIX:-}" ]; then
    for env_dir in "$HOME/venv" /opt/pytorch; do
        if [ -f "$env_dir/bin/activate" ]; then
            source "$env_dir/bin/activate"
            break
        fi
    done
fi

# ---- Pre-flight checks ----
if pgrep -f '[e]lo_sft_training.py' > /dev/null; then
    fail "training is running. Loading another model could use up the memory and crash it, so wait until it finishes"
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || fail "no GPU visible (nvidia-smi failed)"
python -c "import torch; assert torch.cuda.is_available()" || fail "PyTorch can't see the GPU"
python -c "import pandas, sklearn, chess" || fail "missing packages: python -m pip install pandas scikit-learn chess"
CHECKPOINT_PATH="src/runs/supervised/$RUN_NAME/$CHECKPOINT"
[ -f "$CHECKPOINT_PATH" ] || fail "$CHECKPOINT_PATH not found"
STOCKFISH="${STOCKFISH_PATH:-Stockfish/src/stockfish}"
[ -x "$STOCKFISH" ] || fail "$STOCKFISH not found or not executable"

# Let the Python script choose the number of Stockfish engines from the CPU count
unset SLURM_CPUS_PER_GPU SLURM_CPUS_PER_TASK

# ---- Generate ----
OUTPUTS=()
for rating in $TARGET_RATINGS; do
    for w in $SCALES; do
        # The batch size is in the name because it affects which positions a seed gives
        name="${RUN_NAME}_${CHECKPOINT%.pt}_elo${rating}_w${w}_t${TEMPERATURE}_steps${STEPS}_seed${SEED}_n${N_FENS}_b${BATCH_SIZE}.csv"
        echo "=== $(date) | target Elo $rating, w=$w ==="
        python -u src/scripts/generation/generate_positions.py \
            --run_type supervised --run_name "$RUN_NAME" --checkpoint_name "$CHECKPOINT" \
            --target_rating "$rating" --guidance_scale "$w" --seed "$SEED" \
            --n_fens "$N_FENS" --batch_size "$BATCH_SIZE" --temperature "$TEMPERATURE" --steps "$STEPS" \
            --output_file "$OUTPUT_DIR/$name" \
            || fail "generation failed for target Elo $rating, w=$w (see the error above)"
        OUTPUTS+=("src/Generate_positions/$OUTPUT_DIR/$name")
    done
done

# ---- Summary ----
echo "=== Results (these don't show whether the puzzles match the target Elo; that needs PuzzleNet) ==="
python - "${OUTPUTS[@]}" <<'EOF' || fail "could not summarize the results"
import sys
import pandas as pd
for path in sys.argv[1:]:
    d = pd.read_csv(path)
    print(f"target={d.target_rating.iloc[0]:g} w={d.guidance_scale.iloc[0]:g} n={len(d)} "
          f"legal={100 * d.is_legal.mean():.1f}% unique={100 * d.is_puzzle.mean():.1f}%")
EOF
echo "Saved in $REPO_ROOT/src/Generate_positions/$OUTPUT_DIR"
echo "EC2 is still running. Copy the results, then stop the instance if you're done with it."
