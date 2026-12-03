"""Score the sweep from generate_guided.py + recompute_evaluations.py with PuzzleNet (an independent evaluator).

For every CSV (one per target / CFG scale / classifier scale) it reports the legal and unique rates, and, over the
legal AND unique puzzles with a Stockfish solution line, the mean predicted rating, the mean absolute error to the
target and the share within 100 / 250 rating points. 'within250_all' divides by ALL generated puzzles, so a setting
cannot look good by producing few valid puzzles. Needs PUZZLENET_REPO (see puzzlenet_reward.py).

    python src/scripts/evaluation/rating_eval.py --input_dir src/Generate_positions/guidance_sweep
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))   # puzzlenet_reward.py
from puzzlenet_reward import PuzzleNetRating

parser = argparse.ArgumentParser()
parser.add_argument("--input_dir", required=True)
args = parser.parse_args()

predictor = PuzzleNetRating()
name_re = re.compile(r"(?:target([\d.]+)|(test))_cfg([\d.]+)_cg([\d.]+)\.csv")
records = []
for path in sorted(Path(args.input_dir).glob("*_cfg*_cg*.csv")):
    m = name_re.fullmatch(path.name)
    if not m:
        continue
    target, cfg, cg = m.group(1) or "test", float(m.group(3)), float(m.group(4))
    df = pd.read_csv(path)
    if "is_legal" not in df.columns:
        print(f"{path.name}: no Stockfish columns yet, run recompute_evaluations.py first")
        continue
    legal = df["is_legal"].fillna(False).astype(bool)
    unique = df["is_puzzle"].fillna(False).astype(bool)
    valid = legal & unique & df["main_line"].notna()
    rec = {"target": target, "cfg": cfg, "cg": cg, "n": len(df), "legal": legal.mean(), "unique": unique.mean(),
           "n_valid": int(valid.sum())}
    if valid.any():
        pred = predictor(df.loc[valid, "fen"].tolist(), df.loc[valid, "main_line"].tolist()).numpy()
        ok = ~np.isnan(pred)
        err = np.abs(pred[ok] - df.loc[valid, "target_rating"].to_numpy(float)[ok])
        rec.update(mean_pred=pred[ok].mean(), mae=err.mean(), within100=(err <= 100).mean(),
                   within250=(err <= 250).mean(), within250_all=(err <= 250).sum() / len(df))
    records.append(rec)

if not records:
    sys.exit(f"No evaluated CSVs in {args.input_dir}: run generate_guided.py and recompute_evaluations.py first")
summary = pd.DataFrame(records)
for col in ("mean_pred", "mae", "within100", "within250", "within250_all"):   # absent when no puzzle was valid
    if col not in summary:
        summary[col] = np.nan
summary["target_sort"] = pd.to_numeric(summary["target"], errors="coerce").fillna(-1)
summary = summary.sort_values(["cfg", "cg", "target_sort"]).drop(columns="target_sort")
pd.set_option("display.width", 200)
print(summary.round(3).to_string(index=False))

print("\nSlope of mean predicted rating vs target (1.0 would be perfect; predictors compress the extremes):")
numeric = summary.assign(target=pd.to_numeric(summary["target"], errors="coerce")).dropna(subset=["target", "mean_pred"])
for (cfg, cg), g in numeric.groupby(["cfg", "cg"]):
    if g["target"].nunique() >= 2:
        print(f"  cfg={cfg:g} cg={cg:g}: slope {np.polyfit(g['target'], g['mean_pred'], 1)[0]:.3f}")
summary.to_csv(Path(args.input_dir) / "summary.csv", index=False)
