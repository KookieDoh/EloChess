"""How much does PuzzleNet's rating accuracy drop when the opponent's last move (r0) is missing?

Run from anywhere with PUZZLENET_REPO set. Uses only puzzles PuzzleNet never trained on
(its hash-based TEST split), so the numbers are not inflated.

    python check_puzzlenet_r0.py --csv /path/to/lichess_db_puzzle.csv --n 5000
Needs the raw Lichess CSV columns: PuzzleId, FEN, Moves, Rating.
"""
import argparse
import os
import sys

import chess
import numpy as np
import pandas as pd

repo = os.environ.get("PUZZLENET_REPO")
if repo:
    sys.path.append(repo)
from src.neural.predictor import get_predictor
from src.neural.dataset import hash_split, TEST

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--n", type=int, default=5000)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

pred = get_predictor()
assert pred is not None, "PuzzleNet model not found"

df = pd.read_csv(args.csv, usecols=["PuzzleId", "FEN", "Moves", "Rating"])
df = df[df["PuzzleId"].map(hash_split) == TEST]          # puzzles never used for training
df = df.sample(min(args.n, len(df)), random_state=args.seed).reset_index(drop=True)
print(f"{len(df)} held-out puzzles")

with_r0, without_r0 = [], []
for fen, moves in zip(df["FEN"], df["Moves"]):
    ms = moves.split()
    b = chess.Board(fen)
    b.push_uci(ms[0])
    line = [chess.Move.from_uci(u) for u in ms[1:]]
    with_r0.append((b, line, None))                       # move stack kept -> r0 present
    without_r0.append((chess.Board(b.fen()), line, None)) # same position, no history -> r0 zeros

def run(examples):
    p = pred.predict_many(examples)
    return np.array([x.rating for x in p]), np.array([x.rating_sd for x in p])

y = df["Rating"].to_numpy(float)
for name, ex in (("with r0   ", with_r0), ("without r0", without_r0)):
    mu, sd = run(ex)
    err = mu - y
    print(f"{name}: RMSE {np.sqrt((err**2).mean()):6.1f}  bias {err.mean():+7.1f}  "
          f"within100 {(np.abs(err) <= 100).mean():.3f}  mean_sd {sd.mean():.0f}")
    if name.startswith("without"):
        bins = pd.cut(y, [0, 1000, 1500, 2000, 2500, 4000])
        print(pd.DataFrame({"bin": bins, "true": y, "pred": mu}).groupby("bin", observed=True)
              .agg(n=("true", "size"), true=("true", "mean"), pred=("pred", "mean")).round(0))