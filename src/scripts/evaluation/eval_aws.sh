#!/bin/bash
# Evaluate an SFT or RL checkpoint on one AWS EC2 GPU, like colab_eval_sft.ipynb:
#   1. Quality: generates N_TEST_TARGETS positions with test-set targets and reports the legal, unique,
#      counter-intuitive and puzzle rates (with 95% confidence intervals).
#   2. Elo control: also generates N_PER_TARGET positions for each fixed target, then scores everything with PuzzleNet.
# Only reads the checkpoint: it doesn't train anything, and it doesn't stop the instance.
#
# Usage, on the instance (inside tmux, so it survives SSH disconnects):
#   tmux new -s eval
#   RUN_TYPE=supervised RUN_NAME=elo_only_sft CHECKPOINT=model_0050000.pt bash src/scripts/evaluation/eval_aws.sh
#   RUN_TYPE=rl RUN_NAME=rl_theme_elo_lam5_test_aws CHECKPOINT=model_0000500.pt bash src/scripts/evaluation/eval_aws.sh
#   (detach with Ctrl+b then d; reattach with: tmux attach -t eval)
#
# Run the same command again to continue: finished files are skipped and unfinished ones continue.
# Use the same STEPS, TEMPERATURE and numbers of positions for every model you compare.
# Results go to src/Generate_positions/eval/$RUN_TYPE/$RUN_NAME/<checkpoint>/. quality_summary.csv and
# puzzlenet_report.txt there cover the files of the latest run, so copy them before running other settings.
#
# Needs: the checkpoint in src/runs/$RUN_TYPE/$RUN_NAME/, src/dataset/$DATASET_DIR/testset.pt,
# Stockfish 16 at Stockfish/src/stockfish, and PuzzleNet at $PUZZLENET_REPO:
#   git clone https://github.com/Aradevski170802/CHESS_PUzZLeS_RLG ~/PuzzleNet
#   git -C ~/PuzzleNet checkout 65edc7a5c11ba795f7835042da3845d9b3b43322
set -uo pipefail

RUN_TYPE="${RUN_TYPE:-supervised}"             # "supervised" (SFT) or "rl"
RUN_NAME="${RUN_NAME:-elo_only_sft}"           # folder in src/runs/$RUN_TYPE/
CHECKPOINT="${CHECKPOINT:-model_0050000.pt}"
DATASET_DIR="${DATASET_DIR:-with_best_move_sft}"
N_TEST_TARGETS="${N_TEST_TARGETS:-20000}"      # quality, and Elo control with test-set targets
FIXED_TARGETS="${FIXED_TARGETS:-1000 1400 1800 2200}"   # space-separated; "" to skip
N_PER_TARGET="${N_PER_TARGET:-2000}"
SCALES="${SCALES:-1.0}"                        # CFG scales for the fixed targets; only 1.0 for RL models
BATCH_SIZE="${BATCH_SIZE:-2000}"               # lower this if the GPU runs out of memory
STEPS="${STEPS:-256}"                          # same as Table 1
TEMPERATURE="${TEMPERATURE:-1.0}"
STOCKFISH_VERSION="${STOCKFISH_VERSION:-Stockfish 16}"   # the version every evaluation should use
PUZZLENET_COMMIT="65edc7a5c11ba795f7835042da3845d9b3b43322"
export PUZZLENET_REPO="${PUZZLENET_REPO:-$HOME/PuzzleNet}"

fail() { echo "ERROR: $*" >&2; exit 1; }

# Repo root = three levels up from this script (src/scripts/evaluation/)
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

OUT_REL="eval/$RUN_TYPE/$RUN_NAME/${CHECKPOINT%.pt}"   # inside src/Generate_positions/
OUT_DIR="src/Generate_positions/$OUT_REL"
LOG_FILE="${LOG_FILE:-$HOME/eval_${RUN_NAME}_${CHECKPOINT%.pt}.log}"

# ---- Pre-flight checks ----
case "$RUN_TYPE" in supervised|rl) ;; *) fail "RUN_TYPE must be supervised or rl, not $RUN_TYPE" ;; esac
if pgrep -f '[e]lo_sft_training.py|[s]upervised_training.py|[t]rain_rl_ddpo|[g]enerate_positions.py' > /dev/null; then
    fail "training or another generation is running (pgrep -af python shows it). Wait until it finishes"
fi
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || fail "no GPU visible (nvidia-smi failed)"
python -c "import torch; assert torch.cuda.is_available()" || fail "PyTorch can't see the GPU"
python -c "import chess, pandas, sklearn, numpy" 2>/dev/null \
    || fail "missing packages: python -m pip install chess pandas scikit-learn numpy"
CHECKPOINT_PATH="src/runs/$RUN_TYPE/$RUN_NAME/$CHECKPOINT"
[ -f "$CHECKPOINT_PATH" ] || fail "$CHECKPOINT_PATH not found: check RUN_TYPE, RUN_NAME and CHECKPOINT"
[ -f "src/dataset/$DATASET_DIR/testset.pt" ] || fail "src/dataset/$DATASET_DIR/testset.pt not found: copy the test set there"
STOCKFISH="${STOCKFISH_PATH:-Stockfish/src/stockfish}"
[ -x "$STOCKFISH" ] || fail "$STOCKFISH not found or not executable"
sf_version="$("$STOCKFISH" quit 2>/dev/null | head -1)"
case "$sf_version" in
    "$STOCKFISH_VERSION "*) ;;
    *) fail "$STOCKFISH is \"$sf_version\", not $STOCKFISH_VERSION. Install the official sf_16 binary (or set STOCKFISH_VERSION)" ;;
esac
[ "$(git -C "$PUZZLENET_REPO" rev-parse HEAD 2>/dev/null)" = "$PUZZLENET_COMMIT" ] \
    || fail "PuzzleNet isn't at $PUZZLENET_REPO on commit $PUZZLENET_COMMIT (see the clone commands at the top of this script)"

# Check the model, and which parts of the evaluation apply to it
model_info="$(python - "$CHECKPOINT_PATH" <<'EOF'
import sys
sys.path.insert(0, "src")
import torch
ckpt = torch.load(sys.argv[1], map_location="cpu", weights_only=False, mmap=True)
config = ckpt["config"]
kind = "elo_only" if getattr(config, "elo_only", False) else "theme_only" if getattr(config, "theme_only", False) else "theme_elo"
if not config.use_context:
    kind = "unconditional"
is_rl = "rl_settings" in ckpt
print(f"{kind} {int(is_rl)} {getattr(config, 'cond_drop', 0.0)} {int(bool(config.predict_moves))} {ckpt.get('step', 0)} {config.n_steps}")
EOF
)" || fail "could not read $CHECKPOINT_PATH"
read -r KIND IS_RL COND_DROP PREDICT_MOVES CKPT_STEP SFT_STEPS <<< "$model_info"
if [ "$IS_RL" = 1 ]; then
    echo "Model: $KIND RL model, RL step $CKPT_STEP | cond_drop=$COND_DROP (not used: RL doesn't train the null prediction)"
else
    echo "Model: $KIND SFT model, step $CKPT_STEP of $SFT_STEPS | cond_drop=$COND_DROP"
fi
[ "$KIND" != unconditional ] || fail "this model has no target ratings to evaluate"
[ "$PREDICT_MOVES" = 1 ] || echo "NOTE: this model doesn't predict moves"
[ "$IS_RL" = 1 ] && [ "$RUN_TYPE" != rl ] && fail "$CHECKPOINT_PATH is an RL checkpoint: use RUN_TYPE=rl"
for w in $SCALES; do
    if [ "$w" != 1 ] && [ "$w" != 1.0 ]; then
        [ "$IS_RL" = 0 ] || fail "SCALES has $w: CFG isn't valid for RL models, because RL doesn't train the null prediction. Use SCALES=1.0"
        python -c "import sys; sys.exit(not 0 < float(sys.argv[1]) < 1)" "$COND_DROP" \
            || fail "SCALES has $w, but CFG needs a model trained with 0 < cond_drop < 1 (this one has $COND_DROP)"
    fi
done
if [ "$KIND" = theme_only ] && [ -n "$FIXED_TARGETS" ]; then
    echo "NOTE: themes-only models don't use a target rating, so the fixed targets are skipped"
    FIXED_TARGETS=""
fi
free_gb=$(( $(df -Pk . | awk 'NR==2 {print $4}') / 1024 / 1024 ))
[ "$free_gb" -ge 2 ] || fail "only $free_gb GB free on this disk"

# Without the Slurm variables, the script uses one Stockfish engine per CPU (minus 2)
unset SLURM_CPUS_PER_TASK SLURM_NTASKS SLURM_CPUS_PER_GPU
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONIOENCODING=utf-8

echo "$(date) | $CHECKPOINT_PATH | $sf_version | steps=$STEPS t=$TEMPERATURE test=$N_TEST_TARGETS fixed=[$FIXED_TARGETS]x$N_PER_TARGET w=[$SCALES] | results: $OUT_DIR | log: $LOG_FILE" | tee -a "$LOG_FILE"

# ---- Generate (finished files are skipped, and unfinished ones continue) ----
SUFFIX="_steps${STEPS}_t${TEMPERATURE}"
OUTPUTS=()
generate() {   # name n w [extra args]
    local name="$1" n="$2" w="$3"; shift 3
    echo -e "\n===== $(date) | $name: $n positions =====" | tee -a "$LOG_FILE"
    python -u src/scripts/generation/generate_positions.py \
        --run_type "$RUN_TYPE" --run_name "$RUN_NAME" --checkpoint_name "$CHECKPOINT" \
        --dataset_dir "$DATASET_DIR" --context_dataset test \
        --n_fens "$n" --batch_size "$BATCH_SIZE" --steps "$STEPS" --temperature "$TEMPERATURE" \
        --guidance_scale "$w" --output_file "$OUT_REL/$name.csv" "$@" 2>&1 | tee -a "$LOG_FILE"
    [ "${PIPESTATUS[0]}" = 0 ] || fail "generation failed for $name (see the error above)"
    OUTPUTS+=("$OUT_DIR/$name.csv")
}
[ "$N_TEST_TARGETS" -gt 0 ] && generate "test_targets_w1.0$SUFFIX" "$N_TEST_TARGETS" 1.0
if [ -n "$FIXED_TARGETS" ]; then
    for w in $SCALES; do
        for target in $FIXED_TARGETS; do
            generate "target${target}_w${w}$SUFFIX" "$N_PER_TARGET" "$w" --target_rating "$target"
        done
    done
fi
[ "${#OUTPUTS[@]}" -gt 0 ] || fail "nothing to evaluate: set N_TEST_TARGETS or FIXED_TARGETS"

# ---- Puzzle quality, with 95% confidence intervals ----
echo -e "\n===== Puzzle quality =====" | tee -a "$LOG_FILE"
python - "$OUT_DIR/quality_summary.csv" "${OUTPUTS[@]}" <<'EOF' 2>&1 | tee -a "$LOG_FILE"
import math, os, sys
import pandas as pd

def rate(hits, total):
    """Percentage and its 95% confidence interval (the method used in the paper's notebook)."""
    if total == 0:
        return "n/a"
    p = hits / total
    return f"{100 * p:.2f} ± {196 * math.sqrt(p * (1 - p) / total):.2f}"

def true(column):
    return column.astype(str).str.lower().eq("true")

def quality(path):
    d = pd.read_csv(path)
    n = len(d)
    unique = true(d["is_puzzle"])
    counter_intuitive = true(d["counter_intuitive"])
    solved = unique & d["main_line"].notna()
    boards = d.loc[unique, "fen"].astype(str).str.split().str[:4].str.join(" ")   # ignore the move counters
    row = {
        "file": os.path.basename(path), "n": n,
        "legal %": rate(true(d["is_legal"]).sum(), n),
        "unique %": rate(unique.sum(), n),
        "counter-intuitive, of unique %": rate((unique & counter_intuitive).sum(), unique.sum()),
        "puzzle %": rate((unique & counter_intuitive).sum(), n),
        "full solution, of unique %": rate(solved.sum(), unique.sum()),
        "repeated unique positions": int(boards.duplicated().sum()),
    }
    if d["target_themes"].notna().any():   # theme models
        row["themes match, of full solution %"] = rate((solved & true(d["themes_match"])).sum(), solved.sum())
    return row

summary = pd.DataFrame([quality(p) for p in sys.argv[2:]])
summary.to_csv(sys.argv[1], index=False)
print(summary.T.to_string(header=False))
print("Saved", sys.argv[1])
EOF
[ "${PIPESTATUS[0]}" = 0 ] || fail "could not summarize the quality results"

# ---- Elo control (PuzzleNet, CPU only) ----
echo -e "\n===== Elo control (PuzzleNet) =====" | tee -a "$LOG_FILE"
python src/scripts/evaluation/score_puzzlenet.py "${OUTPUTS[@]}" 2>&1 | tee "$OUT_DIR/puzzlenet_report.txt" | tee -a "$LOG_FILE"
[ "${PIPESTATUS[0]}" = 0 ] || fail "PuzzleNet scoring failed (see the error above)"

echo -e "\nSaved in $REPO_ROOT/$OUT_DIR (quality_summary.csv, puzzlenet_report.txt and the CSVs)" | tee -a "$LOG_FILE"
echo "How to read the results: see the last cell of colab_eval_sft.ipynb"
echo "EC2 is still running. Copy the results, then stop the instance if you're done with it."
