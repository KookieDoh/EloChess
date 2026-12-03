"""Classifier checks on AWS (replaces the two Colab steps): encoding check and MAE by masked fraction.

1. ENCODING: guidance.encode_board must reproduce the notebook's PuzzleShard encoding (ported verbatim below) on real
   held-out puzzles with random masked squares, for both sides to move.
2. MAE BY MASKED FRACTION (the notebook's cell 15, on up to --n held-out puzzles): tells you how far into the denoising
   the classifier's rating is usable, and suggests MAX_MASKED_FRAC for the guidance sweep.

Held-out = the notebook's test bucket (blake2b hash of PuzzleId, 95-99), which the classifier never trained on.
Source = lichess_db_puzzle.csv, .csv.zst, or a folder / file of parquet with columns PuzzleId, FEN, Moves, Rating.

    python src/scripts/evaluation/classifier_checks.py --source data/lichess_db_puzzle.csv.zst \
        --checkpoint src/runs/classifier/best_t4.pt
Exits non-zero if the encoding check fails. Writes checks.json and recommended_max_masked_frac.txt next to the checkpoint.
"""
import argparse
import csv
import hashlib
import io
import json
import random
import sys
from pathlib import Path

import chess
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "generation"))   # guidance.py
from guidance import _FLIP, encode_board, load_rating_classifier

PIECE_CODE = {chess.PAWN: 1, chess.KNIGHT: 2, chess.BISHOP: 3, chess.ROOK: 4, chess.QUEEN: 5, chess.KING: 6}


# ---- ported verbatim from the notebook ------------------------------------------------------------------------------
def stable_split(puzzle_id):
    bucket = int.from_bytes(hashlib.blake2b(puzzle_id.encode(), digest_size=8).digest(), 'little') % 100
    return 0 if bucket < 90 else (1 if bucket < 95 else 2)


def presented_position(fen, moves):
    board = chess.Board(fen)
    setup = chess.Move.from_uci(moves.split()[0])
    if setup not in board.legal_moves:
        raise ValueError('illegal setup move')
    board.push(setup)
    pieces = np.zeros(64, dtype=np.uint8)
    for square, piece in board.piece_map().items():
        code = PIECE_CODE[piece.piece_type]
        pieces[square] = code if piece.color == chess.WHITE else code + 6
    return pieces, int(board.turn)


def notebook_encode(codes, mover_white, masked):
    """PuzzleShard.__getitem__ without the random mask. `masked` is indexed by python-chess square."""
    x = np.zeros((64, 16), dtype=np.float32)
    for square, code in enumerate(codes):
        canonical = chess.square_mirror(square) if not mover_white else square
        if masked[square]:
            x[canonical, 12] = 1.0
            continue
        if code == 0:
            continue
        white = code <= 6
        piece_type = (code - 1) % 6
        channel = piece_type if white == mover_white else 6 + piece_type
        x[canonical, channel] = 1.0
    return x


# ---- data -----------------------------------------------------------------------------------------------------------
def iter_rows(source):
    p = Path(source)
    cols = ["PuzzleId", "FEN", "Moves", "Rating"]
    if p.is_dir() or p.suffix == ".parquet":
        import pyarrow.parquet as pq
        for f in (sorted(p.rglob("*.parquet")) if p.is_dir() else [p]):
            try:
                for batch in pq.ParquetFile(f).iter_batches(columns=cols, batch_size=100_000):
                    d = batch.to_pydict()
                    for i in range(len(d["FEN"])):
                        yield {k: d[k][i] for k in cols}
            except Exception as e:
                sys.exit(f"Could not read {cols} from {f}: {e}. The classifier's split needs the PuzzleId column.")
        return
    if p.suffix == ".zst":
        import zstandard
        text = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(p.open("rb")), encoding="utf-8", newline="")
    else:
        text = p.open(newline="", encoding="utf-8")
    yield from csv.DictReader(text)


def load_test_puzzles(source, n, seed):
    held_out, scanned = [], 0
    for row in iter_rows(source):
        scanned += 1
        if scanned % 1_000_000 == 0:
            print(f"  scanned {scanned:,} rows, {len(held_out):,} held-out", flush=True)
        if stable_split(str(row["PuzzleId"])) == 2:
            held_out.append((row["FEN"], row["Moves"], int(row["Rating"])))
    print(f"scanned {scanned:,} rows, {len(held_out):,} in the held-out bucket", flush=True)
    random.Random(seed).shuffle(held_out)
    codes, turns, ratings = [], [], []
    for fen, moves, rating in held_out:
        try:
            c, t = presented_position(fen, moves)
        except (ValueError, IndexError):
            continue
        codes.append(c); turns.append(t); ratings.append(rating)
        if len(codes) == n:
            break
    return np.stack(codes), np.asarray(turns), np.asarray(ratings, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--n", type=int, default=10_000, help="held-out puzzles to evaluate")
    ap.add_argument("--n_encoding", type=int, default=2_000, help="puzzles for the encoding check")
    ap.add_argument("--levels", type=float, nargs="+", default=[0, 0.25, 0.5, 0.6, 0.7, 0.8, 0.9])
    ap.add_argument("--min_skill", type=float, default=0.15,
                    help="a level counts as usable if its MAE beats predicting the mean rating by at least this share")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None, help="default: checks.json next to the checkpoint")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, mean, std = load_rating_classifier(args.checkpoint, device)
    print(f"loaded {args.checkpoint} (rating mean {mean}, sd {std})")
    codes, turns, ratings = load_test_puzzles(args.source, args.n, args.seed)
    n = len(ratings)
    print(f"{n:,} held-out puzzles ready")

    # 1) encoding check against the notebook's own encoding
    rng = np.random.default_rng(args.seed)
    ok = True
    for i in range(min(args.n_encoding, n)):
        masked_sq = rng.random(64) < 0.4
        ref = torch.from_numpy(notebook_encode(codes[i], bool(turns[i]), masked_sq))
        toks = torch.from_numpy(codes[i].astype(np.int64))[_FLIP]           # python-chess square order -> FEN order
        masked_fen = torch.from_numpy(masked_sq)[_FLIP]
        hard = F.one_hot(toks, 13).float() * (~masked_fen)[:, None].float()
        mine = encode_board(hard[None], torch.tensor([float(turns[i])]), masked_fen.float()[None])[0]
        ok &= bool(torch.allclose(ref, mine))
    print(f"\nencode_board matches the notebook on {min(args.n_encoding, n):,} real puzzles: {ok}")

    # 2) MAE by masked fraction (notebook cell 15, batched)
    clean = torch.from_numpy(np.stack([notebook_encode(c, bool(t), np.zeros(64, bool)) for c, t in zip(codes, turns)]))
    base_mae = float(np.mean(np.abs(ratings - mean)))
    var_y = float(np.sum((ratings - ratings.mean()) ** 2))
    print(f"\nbaseline MAE (always predict {mean:.0f}): {base_mae:.1f}")
    print(f"{'masked':>7} {'MAE':>7} {'skill':>7} {'R2':>6} {'corr':>6} {'pred sd':>8} {'bias':>7}")
    results, recommended, still_ok = {}, 0.0, True
    for level in sorted(args.levels):
        torch.manual_seed(args.seed)
        preds = []
        for i in range(0, n, 512):
            x = clean[i:i + 512].clone()
            mask = torch.rand(x.size(0), 64) < level
            x[mask, :12] = 0
            x[mask, 12] = 1
            t = torch.full((x.size(0),), float(level))
            with torch.inference_mode():
                preds.append((net(x.to(device), t.to(device))[0].float() * std + mean).cpu())
        pred = torch.cat(preds).numpy().astype(np.float64)
        err = pred - ratings
        mae, skill = float(np.abs(err).mean()), 1.0 - float(np.abs(err).mean()) / base_mae
        r2, corr = 1.0 - float((err ** 2).sum()) / var_y, float(np.corrcoef(pred, ratings)[0, 1])
        print(f"{level:7.2f} {mae:7.1f} {skill:7.2f} {r2:6.2f} {corr:6.2f} {pred.std():8.0f} {err.mean():+7.1f}")
        results[str(level)] = {"mae": mae, "skill": skill, "r2": r2, "corr": corr, "pred_sd": float(pred.std()),
                               "bias": float(err.mean())}
        still_ok &= skill >= args.min_skill
        if still_ok:
            recommended = level

    print(f"\nrecommended MAX_MASKED_FRAC: {recommended} (highest level where the classifier beats the mean baseline "
          f"by >= {args.min_skill:.0%}, with every lower level also passing)")
    if recommended == 0.0:
        print("WARNING: the classifier is not clearly better than the mean rating on masked boards: guidance would "
              "mostly push on noise. Treat any guidance result with caution.")

    out = Path(args.out) if args.out else Path(args.checkpoint).with_name("checks.json")
    out.write_text(json.dumps({"n": n, "encoding_ok": ok, "baseline_mae": base_mae, "levels": results,
                               "recommended_max_masked_frac": recommended}, indent=2))
    out.with_name("recommended_max_masked_frac.txt").write_text(f"{recommended}\n")
    print(f"wrote {out}")
    if not ok:
        sys.exit("ENCODING MISMATCH: do not run guidance until this is fixed")


if __name__ == "__main__":
    main()
