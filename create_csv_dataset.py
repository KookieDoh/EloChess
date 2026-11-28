import glob, chess, pandas as pd

files = sorted(glob.glob("data/lichess_puzzles_2026-01-05/**/*.parquet", recursive=True))
df = pd.concat(pd.read_parquet(f, columns=["PuzzleId", "FEN", "Moves", "Rating", "Themes"]) for f in files)
df = df[df.Moves.str.split().str.len() >= 2].sample(20_000, random_state=1)

def puzzle_fen(fen, moves):
    b = chess.Board(fen); b.push_uci(moves.split()[0]); return b.fen()

df["Puzzle_FEN"] = [puzzle_fen(f, m) for f, m in zip(df.FEN, df.Moves)]
df["target_themes"] = df.Themes.apply(lambda t: t if isinstance(t, str) else " ".join(map(str, t)))
df["target_rating"] = df.Rating
df.to_csv("src/Generate_positions/arxiv_paper/lichess_eval_20k.csv", index=False)
print("saved", len(df))