"""Build the starting replay buffer for train_rl_ddpo_elo.py from Lichess puzzles. Only needs CPUs.

Keeps puzzles that pass the same checks as initialize_replay_buffer_with_lichess.py (unique, counter-intuitive, and
themes that mostly match), but stops after --n_puzzles and saves solutions that start with the solver's move.
Use the same file for every RL run you compare. RL needs at least 2,000 puzzles.

Usage, from the repo root (needs data/lichess_puzzles_2026-01-05, see make_sft_dataset.py):
    python src/scripts/training/make_rl_seed_buffer.py

Progress is saved after every chunk. Run the same command again to continue.
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import chess
from chess.engine import SimpleEngine

from metrics.cook import cook
from metrics.themes import counter_intuitive, get_unique_puzzle_from_fen

REPO = Path(__file__).resolve().parents[3]
MAX_FEN, MAX_PV, MAX_THEMES = 88, 100, 138  # ReplayBuffer skips anything longer

engine = None


def start_engine():
    global engine
    default = REPO / "Stockfish" / "src" / ("stockfish.exe" if os.name == "nt" else "stockfish")
    engine = SimpleEngine.popen_uci(os.environ.get("STOCKFISH_PATH") or str(default))
    engine.configure({"Threads": 1, "Hash": 64})


def check_puzzle(row):
    """Return (puzzle or None, error or None)."""
    try:
        moves = row["Moves"].split()
        themes = row["Themes"]
        themes = themes.split() if isinstance(themes, str) else list(themes or [])
        if len(moves) < 2:
            return None, None
        board = chess.Board(row["FEN"])
        board.push_uci(moves[0])  # the opponent's move; the solver moves next
        fen, pv = board.fen(), " ".join(moves[1:])
        if len(fen) > MAX_FEN or len(pv) > MAX_PV or len(" ".join(themes)) > MAX_THEMES:
            return None, None

        engine.configure({"Clear Hash": None})
        puzzle = get_unique_puzzle_from_fen(fen, engine)
        if puzzle is None:
            return None, None
        engine.configure({"Clear Hash": None})
        if not counter_intuitive(fen, engine):
            return None, None
        found_themes = cook(puzzle, engine)
        if len(set(found_themes) & set(themes)) <= len(found_themes) / 2:
            return None, None
        return {"fen": fen, "pv": pv, "themes": themes, "rating": float(row["Rating"])}, None
    except Exception as e:
        try:
            engine.close()
        except Exception:
            pass
        start_engine()
        return None, f"{type(e).__name__}: {e}"


def save(path, data):
    """Write to a temporary file first, so an interruption can't damage the saved progress."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data), encoding="utf-8")
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default="data/lichess_puzzles_2026-01-05")
    parser.add_argument("--output", type=Path, default=Path("src/dataset/rl_seed_buffer.json"))
    parser.add_argument("--n_puzzles", type=int, default=3000)
    parser.add_argument("--workers", type=int, default=min(12, max(1, (os.cpu_count() or 1) - 2)),
                        help="Stockfish engines to run at once; lower this if memory runs out")
    parser.add_argument("--chunk_size", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0, help="order in which puzzles are checked")
    args = parser.parse_args()

    # Imported here so the worker processes don't load them, which saves a lot of memory on Windows
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    files = sorted(glob.glob(os.path.join(args.source, "**", "*.parquet"), recursive=True))
    if not files:
        sys.exit(f"No parquet files found under {args.source}")
    table = pa.concat_tables([pq.read_table(f, columns=["FEN", "Moves", "Rating", "Themes"]) for f in files])
    order = np.random.default_rng(args.seed).permutation(table.num_rows)

    settings = {"seed": args.seed, "n_source_puzzles": table.num_rows}
    data = {"settings": settings, "rows_checked": 0, "puzzles": []}
    if args.output.exists():
        data = json.loads(args.output.read_text(encoding="utf-8"))
        if data["settings"] != settings:
            sys.exit(f"ERROR: {args.output} was made with {data['settings']}, not {settings}. Use a new --output.")
        print(f"Continuing: {len(data['puzzles'])} puzzles found in {data['rows_checked']:,} checked")

    start, start_rows, start_found = perf_counter(), data["rows_checked"], len(data["puzzles"])
    if start_found < args.n_puzzles:
        print(f"Using {args.workers} Stockfish engines", flush=True)
        with mp.Pool(args.workers, initializer=start_engine) as pool:
            while len(data["puzzles"]) < args.n_puzzles and data["rows_checked"] < table.num_rows:
                i = data["rows_checked"]
                rows = table.take(pa.array(order[i:i + args.chunk_size])).to_pylist()
                results = pool.map(check_puzzle, rows, chunksize=4)
                errors = [error for _, error in results if error]
                if len(errors) > len(rows) / 4:
                    sys.exit(f"ERROR: {len(errors)}/{len(rows)} puzzles failed, e.g. {errors[0]}. This chunk wasn't saved.")
                if errors:
                    print(f"WARNING: skipped {len(errors)} puzzles, e.g. {errors[0]}")
                data["puzzles"] += [puzzle for puzzle, _ in results if puzzle]
                data["rows_checked"] += len(rows)
                save(args.output, data)

                found = len(data["puzzles"])
                hours = (perf_counter() - start) / 3600
                new = found - start_found
                left = f"about {hours * max(0, args.n_puzzles - found) / new:.1f} h left" if new else "no estimate yet"
                print(f"{found}/{args.n_puzzles} puzzles | {data['rows_checked']:,} checked "
                      f"({(data['rows_checked'] - start_rows) / (hours * 3600):.1f}/s) | {left}", flush=True)

    if len(data["puzzles"]) < args.n_puzzles:
        sys.exit(f"ERROR: checked every puzzle but found only {len(data['puzzles'])}")
    print(f"Done: {len(data['puzzles'])} puzzles in {args.output}")


if __name__ == "__main__":
    main()
