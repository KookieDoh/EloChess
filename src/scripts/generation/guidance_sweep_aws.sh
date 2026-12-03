#!/bin/bash
# CFG x classifier-guidance sweep on a single-GPU AWS EC2 instance: generate, add Stockfish metrics, score with PuzzleNet.
#
# Usage, on the instance (inside tmux, so it survives SSH disconnects):
#   tmux new -s sweep
#   N=64 STEPS=64 CG_SCALES="0 1" TARGETS="1000 2200" OUT_DIR=guidance_smoke bash src/scripts/generation/guidance_sweep_aws.sh   # smoke test first
#   bash src/scripts/generation/guidance_sweep_aws.sh                                                                          # classifier-guidance sweep
#   CFG_SCALES="1 2 3 4" CG_SCALES="0" OUT_DIR=cfg_sweep bash src/scripts/generation/guidance_sweep_aws.sh                    # CFG only
#
# Any setting below can be overridden from the environment. Existing CSVs are skipped, so rerunning resumes.
# Needs: the Elo-only checkpoint, the classifier checkpoint (best_t4.pt from the Colab notebook), Stockfish at
# Stockfish/src/stockfish, and PuzzleNet at $PUZZLENET_REPO (same clone as rl_aws.sh).
# This script does not stop the instance: copy src/Generate_positions/$OUT_DIR somewhere safe, then stop it.
set -uo pipefail

RUN_TYPE="${RUN_TYPE:-supervised}"
RUN_NAME="${RUN_NAME:-elo_only_sft}"
CHECKPOINT="${CHECKPOINT:-model_0200000.pt}"
TARGETS="${TARGETS:-1000 1400 1800 2200}"
CFG_SCALES="${CFG_SCALES:-1}"
CG_SCALES="${CG_SCALES:-0 0.5 1 2 4}"
N="${N:-1000}"                       # puzzles per setting
BATCH="${BATCH:-500}"                # lower this if the GPU runs out of memory
STEPS="${STEPS:-256}"
CLASSIFIER="${CLASSIFIER:-src/runs/classifier/best_t4.pt}"
MAX_MASKED_FRAC="${MAX_MASKED_FRAC:-0.9}"   # guide only once this share of board squares or fewer are still masked
SIGMA="${SIGMA:-250}"                        # rating error at which the push reaches full strength
CLF_MODE="${CLF_MODE:-masked}"               # masked (as trained) or soft
PROMPTS="${PROMPTS:-fixed}"                  # fixed: the TARGETS | test: target ratings from the test set (comparable to your other rows)
DATASET_DIR="${DATASET_DIR:-with_best_move_sft}"
OUT_DIR="${OUT_DIR:-guidance_sweep}"
PUZZLENET_COMMIT="65edc7a5c11ba795f7835042da3845d9b3b43322"
export PUZZLENET_REPO="${PUZZLENET_REPO:-$HOME/PuzzleNet}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)" || exit 1
cd "$REPO_ROOT" || exit 1

if [ -z "${VIRTUAL_ENV:-}" ] && [ -z "${CONDA_PREFIX:-}" ]; then
    for env_dir in "$HOME/venv" /opt/pytorch; do
        if [ -f "$env_dir/bin/activate" ]; then source "$env_dir/bin/activate"; break; fi
    done
fi

fail() { echo "ERROR: $*" >&2; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || fail "no GPU visible (nvidia-smi failed)"
python -c "import torch; assert torch.cuda.is_available()" || fail "PyTorch can't see the GPU"
python -c "import chess, rapidfuzz, pandas, sklearn" 2>/dev/null || fail "missing packages: python -m pip install chess rapidfuzz pandas scikit-learn"
[ -f "src/runs/$RUN_TYPE/$RUN_NAME/$CHECKPOINT" ] || fail "src/runs/$RUN_TYPE/$RUN_NAME/$CHECKPOINT not found"
[ -x Stockfish/src/stockfish ] || fail "Stockfish/src/stockfish not found (see rl_aws.sh for the install commands)"
[ "$(git -C "$PUZZLENET_REPO" rev-parse HEAD 2>/dev/null)" = "$PUZZLENET_COMMIT" ] \
    || fail "PuzzleNet isn't at $PUZZLENET_REPO on commit $PUZZLENET_COMMIT"
[ -f src/scripts/generation/guidance.py ] || fail "src/scripts/generation/guidance.py not found"
CLF_CHECK=()
for s in $CG_SCALES; do
    if [ "$s" != "0" ]; then
        [ -f "$CLASSIFIER" ] || fail "$CLASSIFIER not found: copy best_t4.pt there, or set CLASSIFIER"
        CLF_CHECK=(--checkpoint "$CLASSIFIER")
        break
    fi
done
python src/scripts/generation/guidance.py "${CLF_CHECK[@]}" || fail "the guidance self-test failed"

echo "$(date) | $RUN_NAME/$CHECKPOINT targets=[$TARGETS] cfg=[$CFG_SCALES] cg=[$CG_SCALES] n=$N steps=$STEPS -> $OUT_DIR"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
python -u src/scripts/generation/generate_guided.py \
    --run_type "$RUN_TYPE" --run_name "$RUN_NAME" --checkpoint_name "$CHECKPOINT" --output_dir "$OUT_DIR" \
    --targets $TARGETS --cfg_scales $CFG_SCALES --cg_scales $CG_SCALES \
    --n_per_config "$N" --batch_size "$BATCH" --steps "$STEPS" --classifier_checkpoint "$CLASSIFIER" \
    --prompts "$PROMPTS" --dataset_dir "$DATASET_DIR" --classifier_max_masked_frac "$MAX_MASKED_FRAC" --classifier_sigma "$SIGMA" --classifier_mode "$CLF_MODE" \
    || fail "generation failed"

# One Stockfish engine per CPU (minus 2); adds legality, uniqueness, counter-intuitiveness and the solution line
unset SLURM_CPUS_PER_TASK SLURM_NTASKS SLURM_CPUS_PER_GPU
python -u src/scripts/evaluation/recompute_evaluations.py --input_file "Generate_positions/$OUT_DIR" --in_place \
    || fail "Stockfish evaluation failed"
python src/scripts/evaluation/rating_eval.py --input_dir "src/Generate_positions/$OUT_DIR"
echo "Done. Results: src/Generate_positions/$OUT_DIR/summary.csv. EC2 is still running: copy the results, then stop it."
