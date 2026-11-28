"""
To get lichess dataset locally (should already be in data/) on this repo
pip install chess pandas pyarrow torch
python -c "from huggingface_hub import HfApi, snapshot_download; r=[c.commit_id for c in HfApi().list_repo_commits('Lichess/chess-puzzles', repo_type='dataset') if c.commit_id.startswith('b57be21d4e')][0]; print(snapshot_download('Lichess/chess-puzzles', repo_type='dataset', revision=r, local_dir='data/lichess_puzzles_2026-01-05'))"

Need to run:
python make_testset.py

Note this script was made by generative AI to make 
the test set in the format generate_positions.py expects
"""

import sys, os, glob
import chess
import pandas as pd
import torch
from torch.utils.data import TensorDataset

sys.path.insert(0, "src")
from tokenization.tokenization import tokenize

# 1. Load the 2026-01-05 Lichess snapshot (parquet from Hugging Face)
files = sorted(glob.glob("data/lichess_puzzles_2026-01-05/**/*.parquet", recursive=True))
if not files:
    sys.exit("No parquet files found - check the download folder")
df = pd.concat(pd.read_parquet(f) for f in files)
print("columns:", df.columns.tolist(), "| puzzles:", len(df))
df = df[["PuzzleId", "FEN", "Moves", "Rating", "Themes"]]
df = df[df.Moves.str.split().str.len() >= 2]

# 2. Held-out split (the authors' exact split isn't published)
test = df.sample(frac=0.1, random_state=0).reset_index(drop=True)

# 3. Puzzle position = FEN after the opponent's first move
def puzzle_fen(fen, moves):
    b = chess.Board(fen)
    b.push_uci(moves.split()[0])
    return b.fen()

test["Puzzle_FEN"] = [puzzle_fen(f, m) for f, m in zip(test.FEN, test.Moves)]

# 4. The tokenizer handles only 2-digit halfmove / 3-digit fullmove counters
ok = test.Puzzle_FEN.apply(lambda f: len(f.split()[4]) <= 2 and len(f.split()[5]) <= 3)
test = test[ok].reset_index(drop=True)


# Themes may be lists/arrays in the parquet, or missing - normalise to space-separated strings
def themes_to_str(t):
    if isinstance(t, str):
        return t
    if t is None or (isinstance(t, float) and pd.isna(t)):
        return ""
    return " ".join(map(str, t))   # list / numpy array

print("Themes type example:", type(test.Themes.iloc[0]), repr(test.Themes.iloc[0])[:80])
test["Themes"] = test.Themes.apply(themes_to_str)


# 5. Tokenize and save
fens, moves, themes, ratings = tokenize(test)
out = "src/dataset/with_best_move/testset.pt"
os.makedirs(os.path.dirname(out), exist_ok=True)
torch.save(TensorDataset(fens, moves, themes, ratings), out)
print(f"saved {len(test)} puzzles -> {out}")