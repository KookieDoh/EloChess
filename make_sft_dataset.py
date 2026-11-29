"""
Build the train / test splits for supervised training (supervised_training.py and elo_sft_training.py).

Unlike make_testset.py (which only builds a conditioning-context test set for generate_positions.py when
replicating baselines), this writes BOTH trainset.pt and testset.pt from one disjoint split, in the format the
training scripts expect: TensorDataset(fen tokens, best-move tokens, multi-hot themes, scaled rating).

It writes to src/dataset/<out_dir> (default: with_best_move_sft) so it never overwrites the replication
test set in src/dataset/with_best_move. Point the training scripts at it with --dataset_dir with_best_move_sft.

Expects the same Hugging Face Lichess snapshot as make_testset.py (data/lichess_puzzles_2026-01-05), e.g.:
pip install chess pandas pyarrow torch huggingface_hub
python -c "from huggingface_hub import HfApi, snapshot_download; r=[c.commit_id for c in HfApi().list_repo_commits('Lichess/chess-puzzles', repo_type='dataset') if c.commit_id.startswith('b57be21d4e')][0]; print(snapshot_download('Lichess/chess-puzzles', repo_type='dataset', revision=r, local_dir='data/lichess_puzzles_2026-01-05'))"

Usage (from the repo root):
python make_sft_dataset.py [--out_dir with_best_move_sft] [--n_test 50000] [--seed 0]

Use the SAME output files for the theme baseline and the Elo-only run, so the comparison is fair.
"""

import argparse
import glob
import os
import sys

import chess
import pandas as pd
import torch
from torch.utils.data import TensorDataset

sys.path.insert(0, "src")
from tokenization.tokenization import tokenize


def puzzle_fen(fen, moves):
    # Puzzle position = FEN after the opponent's first move (the solver is to move)
    board = chess.Board(fen)
    board.push_uci(moves.split()[0])
    return board.fen()


def themes_to_str(t):
    # Themes may be lists/arrays in the parquet, or missing - normalise to space-separated strings
    if isinstance(t, str):
        return t
    if t is None or (isinstance(t, float) and pd.isna(t)):
        return ""
    return " ".join(map(str, t))


def prepare(d):
    d = d.reset_index(drop=True).copy()
    d["Puzzle_FEN"] = [puzzle_fen(f, m) for f, m in zip(d.FEN, d.Moves)]
    # The tokenizer only handles 2-digit halfmove / 3-digit fullmove counters
    ok = d.Puzzle_FEN.apply(lambda f: len(f.split()[4]) <= 2 and len(f.split()[5]) <= 3)
    d = d[ok].reset_index(drop=True)
    d["Themes"] = d.Themes.apply(themes_to_str)
    return d


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, default="data/lichess_puzzles_2026-01-05")
    parser.add_argument("--out_dir", type=str, default="with_best_move_sft", help="folder under src/dataset/")
    parser.add_argument("--n_test", type=int, default=50_000, help="held-out puzzles (thesis uses 50,000)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    out_dir = os.path.join("src", "dataset", args.out_dir)
    if os.path.abspath(out_dir) == os.path.abspath(os.path.join("src", "dataset", "with_best_move")):
        sys.exit("Refusing to write to src/dataset/with_best_move: that holds the baseline-replication test set")

    files = sorted(glob.glob(os.path.join(args.source, "**", "*.parquet"), recursive=True))
    if not files:
        sys.exit(f"No parquet files found under {args.source} - check the download folder")

    # reset_index after concat: every parquet file's index starts at 0, and the split below is index-based
    df = pd.concat(pd.read_parquet(f) for f in files).reset_index(drop=True)
    print("columns:", df.columns.tolist(), "| puzzles:", len(df))
    df = df[["PuzzleId", "FEN", "Moves", "Rating", "Themes"]]
    df = df.drop_duplicates(subset="PuzzleId")
    df = df[df.Moves.str.split().str.len() >= 2].reset_index(drop=True)  # need a solver move after the opponent's

    # Disjoint split (the authors' exact split isn't published)
    test_idx = df.sample(n=args.n_test, random_state=args.seed).index
    splits = {"testset": df.loc[test_idx], "trainset": df.drop(test_idx)}

    os.makedirs(out_dir, exist_ok=True)
    for name, d in splits.items():
        print(f"preparing {name} ({len(d)} puzzles)...")
        d = prepare(d)
        out = os.path.join(out_dir, f"{name}.pt")
        torch.save(TensorDataset(*tokenize(d)), out)
        d[["PuzzleId"]].to_csv(os.path.join(out_dir, f"{name}_ids.csv"), index=False)  # record the split
        print(f"saved {len(d)} puzzles -> {out}")


if __name__ == "__main__":
    main()
