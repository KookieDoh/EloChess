#!/bin/bash
# The whole classifier-guidance pipeline on one single-GPU AWS EC2 instance, from the Lichess data and the classifier
# checkpoint to the final comparison table:
#   1. classifier checks   encoding vs the notebook + MAE by masked fraction -> picks MAX_MASKED_FRAC
#   2. smoke test          tiny sweep (a few minutes) to catch problems before the long runs
#   3. CFG sweep           CFG scales alone, then picks the best one by mean within-250 rate
#   4. guidance sweep      classifier guidance on top of that CFG scale (cg=0 is the same-seed baseline)
#   5. summary             one table over both sweeps
# (The classifier itself is still trained in the Colab notebook; copy best_t4.pt to the instance.)
#
# Usage, on the instance (inside tmux, so it survives SSH disconnects):
#   tmux new -s guidance
#   bash src/scripts/generation/guidance_pipeline_aws.sh
#   (detach with Ctrl+b then d; reattach with: tmux attach -t guidance)
#
# Every step is skipped if its output already exists, so the same command resumes after a stop or a failure.
# Any setting can be overridden from the environment, e.g.:
#   N_SWEEP=2000 TARGETS="1000 1500 2000 2500" bash src/scripts/generation/guidance_pipeline_aws.sh
#   BEST_CFG=2 MAX_MASKED_FRAC=0.7 bash ...      # skip the automatic choices
#   SKIP_SMOKE=1 bash ...
#
# Needs: the Elo-only checkpoint, src/runs/classifier/best_t4.pt, Stockfish at Stockfish/src/stockfish, PuzzleNet at
# $PUZZLENET_REPO (as in rl_aws.sh), and the Lichess puzzle file with PuzzleId:
#   mkdir -p data && wget -c -O data/lichess_db_puzzle.csv.zst https://database.lichess.org/lichess_db_puzzle.csv.zst
# PROMPTS=test uses target ratings from the test set (same prompt distribution as your other table rows) and writes
# to cfg_sweep_test / cg_sweep_test; run it after the default pass, then build the table with make_results_table.py.
# This script does not stop the instance: copy src/Generate_positions/{cfg_sweep,cg_sweep}* and
# src/runs/classifier/checks.json somewhere safe, then stop (not terminate) it.
set -uo pipefail

LICHESS_SOURCE="${LICHESS_SOURCE:-data/lichess_db_puzzle.csv.zst}"
CLASSIFIER="${CLASSIFIER:-src/runs/classifier/best_t4.pt}"
N_CHECK="${N_CHECK:-10000}"
N_SWEEP="${N_SWEEP:-1000}"
CFG_SCALES_A="${CFG_SCALES_A:-1 2 3 4}"
CG_SCALES_B="${CG_SCALES_B:-0 0.5 1 2 4}"
SKIP_SMOKE="${SKIP_SMOKE:-0}"
export PROMPTS="${PROMPTS:-fixed}"   # fixed targets (diagnostic) | test: target ratings from the test set (for the results table)
SFX=""; [ "$PROMPTS" = test ] && SFX="_test"
export CLASSIFIER
export TARGETS="${TARGETS:-1000 1400 1800 2200}"
export RUN_TYPE="${RUN_TYPE:-supervised}" RUN_NAME="${RUN_NAME:-elo_only_sft}" CHECKPOINT="${CHECKPOINT:-model_0050000.pt}"
export PUZZLENET_REPO="${PUZZLENET_REPO:-$HOME/PuzzleNet}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)" || exit 1
cd "$REPO_ROOT" || exit 1
if [ -z "${VIRTUAL_ENV:-}" ] && [ -z "${CONDA_PREFIX:-}" ]; then
    for env_dir in "$HOME/venv" /opt/pytorch; do
        if [ -f "$env_dir/bin/activate" ]; then source "$env_dir/bin/activate"; break; fi
    done
fi

fail() { echo "ERROR: $*" >&2; exit 1; }
step() { echo; echo "=================== $(date '+%H:%M:%S') | $* ==================="; }
SWEEP=src/scripts/generation/guidance_sweep_aws.sh
CHECKS_DIR="$(dirname "$CLASSIFIER")"

step "pre-flight"
[ -e "$LICHESS_SOURCE" ] || fail "$LICHESS_SOURCE not found (see the wget command at the top of this script, or set LICHESS_SOURCE)"
[ -f "$CLASSIFIER" ] || fail "$CLASSIFIER not found: copy best_t4.pt from Colab (scp) or set CLASSIFIER"
[ -f "$SWEEP" ] || fail "$SWEEP not found"
python -c "import torch; assert torch.cuda.is_available()" || fail "PyTorch can't see the GPU"
python -c "import chess, pandas" 2>/dev/null || fail "missing packages: python -m pip install chess pandas rapidfuzz scikit-learn"
case "$LICHESS_SOURCE" in
    *.zst) python -c "import zstandard" 2>/dev/null || fail "python -m pip install zstandard" ;;
    *.parquet|*/) python -c "import pyarrow" 2>/dev/null || fail "python -m pip install pyarrow" ;;
esac

step "1/5 classifier checks (encoding + MAE by masked fraction)"
if [ -f "$CHECKS_DIR/checks.json" ]; then
    echo "already done: $CHECKS_DIR/checks.json"
else
    python -u src/scripts/evaluation/classifier_checks.py --source "$LICHESS_SOURCE" --checkpoint "$CLASSIFIER" \
        --n "$N_CHECK" || fail "classifier checks failed (an encoding mismatch means guidance must not be run)"
fi
export MAX_MASKED_FRAC="${MAX_MASKED_FRAC:-$(cat "$CHECKS_DIR/recommended_max_masked_frac.txt")}"
echo "using MAX_MASKED_FRAC=$MAX_MASKED_FRAC"

step "2/5 smoke test"
if [ "$SKIP_SMOKE" = 1 ] || [ -f src/Generate_positions/guidance_smoke/summary.csv ]; then
    echo "skipped"
else
    N=64 STEPS=64 TARGETS="1000 2200" CFG_SCALES="1" CG_SCALES="0 1" OUT_DIR=guidance_smoke bash "$SWEEP" \
        || fail "smoke test failed: fix this before the long runs"
fi

step "3/5 CFG sweep: cfg=[$CFG_SCALES_A]"
if [ -f src/Generate_positions/cfg_sweep$SFX/summary.csv ] && [ "${REDO_CFG:-0}" != 1 ]; then
    echo "already done: src/Generate_positions/cfg_sweep$SFX/summary.csv"
else
    N="$N_SWEEP" CFG_SCALES="$CFG_SCALES_A" CG_SCALES="0" OUT_DIR="cfg_sweep$SFX" bash "$SWEEP" || fail "CFG sweep failed"
fi
if [ -z "${BEST_CFG:-}" ]; then
    BEST_CFG="$(SFX="$SFX" python - <<'PY'
import os
import pandas as pd
s = pd.read_csv("src/Generate_positions/cfg_sweep" + os.environ["SFX"] + "/summary.csv")
s = s[s["cg"] == 0]
col = "within250_all" if "within250_all" in s else None
print(f"{s.groupby('cfg')[col].mean().fillna(0).idxmax():g}" if col else "1")
PY
)"
fi
echo "best CFG scale: $BEST_CFG (override with BEST_CFG=...)"

step "4/5 classifier-guidance sweep: cfg=$BEST_CFG cg=[$CG_SCALES_B] max_masked_frac=$MAX_MASKED_FRAC"
if [ -f src/Generate_positions/cg_sweep$SFX/summary.csv ] && [ "${REDO_CG:-0}" != 1 ]; then
    echo "already done: src/Generate_positions/cg_sweep$SFX/summary.csv"
else
    N="$N_SWEEP" CFG_SCALES="$BEST_CFG" CG_SCALES="$CG_SCALES_B" OUT_DIR="cg_sweep$SFX" bash "$SWEEP" || fail "guidance sweep failed"
fi

step "5/5 summary"
SFX="$SFX" python - <<'PY'
import os
import pandas as pd
from pathlib import Path
frames = []
for name in ("cfg_sweep" + os.environ["SFX"], "cg_sweep" + os.environ["SFX"]):
    p = Path(f"src/Generate_positions/{name}/summary.csv")
    if p.exists():
        d = pd.read_csv(p); d["sweep"] = name; frames.append(d)
s = pd.concat(frames)
t = s.groupby(["sweep", "cfg", "cg"]).agg(legal=("legal", "mean"), unique=("unique", "mean"), mae=("mae", "mean"),
                                          within250_all=("within250_all", "mean"))
pd.set_option("display.width", 160)
print("Means over the target ratings (within250_all counts every generated puzzle; compare cg=0 vs cg>0 at the same cfg):")
print(t.round(3).to_string())
PY
echo
echo "Done at $(date). Results: src/Generate_positions/{cfg_sweep,cg_sweep}$SFX/summary.csv and $CHECKS_DIR/checks.json"
echo "EC2 is still running: copy the results, then stop the instance."
