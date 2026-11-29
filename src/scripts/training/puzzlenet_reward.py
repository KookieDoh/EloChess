"""Adapter: PuzzleNet (Aradevski170802/CHESS_PUzZLeS_RLG) as the rating predictor for RL.

Interface used by train_rl_ddpo_elo_patched.py:
    predictor(fens: list[str], pvs: list[str]) -> torch.Tensor (N,) unscaled Glicko-2 rating (NaN on failure)

  * fens : generated position, solver to move (the position AFTER the opponent's move)
  * pvs  : space-separated UCI solution line, solver's first move first
           (this is what get_reward already builds as `unique_batch_pvs`)

The opponent's previous move (r0) is NOT available for generated puzzles. encode_line leaves the r0
block zero when the board has no move stack, which is also what this adapter does. Check how much
that costs with check_puzzlenet_r0.py before trusting the predictions.

Set PUZZLENET_REPO to the root of the PuzzleNet repo (the folder containing `src/`), and make sure
src/data/models/puzzlenet.npz (or PUZZLENET_MODEL) exists.
"""
import os
import sys

import chess
import torch


def _import_predictor():
    repo = os.environ.get("PUZZLENET_REPO")
    if repo and repo not in sys.path:
        sys.path.append(repo)   # appended, so it cannot shadow your own modules
    from src.neural.predictor import get_predictor
    return get_predictor()


class PuzzleNetRating:
    def __init__(self, max_plies=None):
        self.predictor = _import_predictor()
        if self.predictor is None:
            raise RuntimeError("PuzzleNet model not found: check PUZZLENET_REPO / PUZZLENET_MODEL "
                               "and that PUZZLENET is not 'off'")
        self.max_plies = max_plies   # None = full line, so the mate verdict is computed by play-out
        self.last_sd = None

    def __call__(self, fens, pvs):
        n = len(fens)
        out = torch.full((n,), float("nan"))
        sd = torch.full((n,), float("nan"))
        examples, keep = [], []
        for k, (fen, pv) in enumerate(zip(fens, pvs)):
            try:
                board = chess.Board(fen)                      # fresh board: empty move stack -> r0 = zeros
                line = [chess.Move.from_uci(u) for u in pv.split()]
                if self.max_plies:
                    line = line[: self.max_plies]
                if not line:
                    continue
                examples.append((board, line, None))
                keep.append(k)
            except Exception:
                continue
        if examples:
            preds = self.predictor.predict_many(examples)
            out[keep] = torch.tensor([p.rating for p in preds], dtype=torch.float32)
            sd[keep] = torch.tensor([p.rating_sd for p in preds], dtype=torch.float32)
        self.last_sd = sd
        return out
