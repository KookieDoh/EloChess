"""Compare PuzzleNet's predicted ratings with the target ratings of generated puzzles.

Reads CSVs from generate_positions.py or evaluate_checkpoints.py. It doesn't change them, generate positions or use
a GPU or Stockfish. PuzzleNet needs a solution line, so only unique positions with a saved main_line are scored.

Setup (once):
    git clone https://github.com/Aradevski170802/CHESS_PUzZLeS_RLG ~/PuzzleNet
    export PUZZLENET_REPO=~/PuzzleNet

Usage:
    python src/scripts/evaluation/score_puzzlenet.py src/Generate_positions/aws_cfg/*.csv
    python src/scripts/evaluation/score_puzzlenet.py results.csv --output scores/results_scored.csv

Files whose settings differ only in --target_rating are combined, so one row compares all of a model's targets at
one guidance scale. Files without a .settings.json file are reported separately.

The shuffled columns give each prediction another puzzle's target from the same group. If a model follows its targets,
its error should be clearly lower than the shuffled error. They need more than one target rating.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SRC))
sys.path.append(str(SRC / "scripts" / "training"))  # puzzlenet_reward.py

from generation_settings import settings_path

REWARD_WIDTH = 500  # r_ELO = max(0, 1 - |predicted - target| / 500)
N_SHUFFLES = 200
BINS = [0, 1000, 1500, 2000, 2500, 4000]


def load_results(path):
    df = pd.read_csv(path)
    if "predicted_rating" in df.columns:
        raise SystemExit(f"ERROR: {path} is a file of scores, not generated positions. Leave it out.")
    missing = {"fen", "main_line", "is_puzzle", "target_rating"} - set(df.columns)
    if missing:
        raise SystemExit(f"ERROR: {path} has no {', '.join(sorted(missing))} column")
    if df.empty or df["target_rating"].isna().any():
        raise SystemExit(f"ERROR: {path} is empty or has rows without a target rating")
    return df


def describe(path, settings):
    """Return (key, label). Files with the same key are combined."""
    if settings is None:
        return str(path.resolve()), path.name
    # Don't combine fixed targets with targets sampled from the dataset
    shared = {k: v for k, v in settings.items() if k != "target_rating"}
    shared["fixed_target"] = settings["target_rating"] is not None
    label = (f"{settings['checkpoint']} w={settings['guidance_scale']:g} seed={settings['seed']} "
             f"{'fixed targets' if shared['fixed_target'] else 'dataset targets'}")
    return json.dumps(shared, sort_keys=True), label


def summarize(scored, rng):
    target = scored["target_rating"].to_numpy(float)
    pred = scored["predicted_rating"].to_numpy(float)
    nan = float("nan")
    out = dict.fromkeys(["MAE", "MAE_95CI", "RMSE", "bias", "within500%", "r_ELO", "spearman",
                         "shuffled_MAE", "shuffled_within500%"], nan)
    if len(scored) == 0:
        return out
    err = pred - target
    abs_err = np.abs(err)
    out.update({
        "MAE": abs_err.mean(),
        "MAE_95CI": 1.96 * abs_err.std(ddof=1) / np.sqrt(len(err)) if len(err) > 1 else nan,
        "RMSE": np.sqrt((err ** 2).mean()),
        "bias": err.mean(),
        "within500%": 100 * (abs_err <= REWARD_WIDTH).mean(),
        "r_ELO": np.maximum(0, 1 - abs_err / REWARD_WIDTH).mean(),
    })
    if len(np.unique(target)) > 1:
        if len(np.unique(pred)) > 1:
            out["spearman"] = np.corrcoef(pd.Series(target).rank(), pd.Series(pred).rank())[0, 1]
        shuffled = np.stack([np.abs(pred - rng.permutation(target)) for _ in range(N_SHUFFLES)])
        out["shuffled_MAE"] = shuffled.mean()
        out["shuffled_within500%"] = 100 * (shuffled <= REWARD_WIDTH).mean()
    return out


def by_target(scored):
    """Mean prediction for each target, or for each range if there are many different targets."""
    target = scored["target_rating"]
    if target.nunique() <= 10:
        groups, name = target, "target"
    else:
        groups, name = pd.cut(target, BINS), "target_range"
    return (scored.groupby(groups.rename(name), observed=True)
            .agg(n=("target_rating", "size"), mean_target=("target_rating", "mean"),
                 mean_predicted=("predicted_rating", "mean"), MAE=("abs_error", "mean"))
            .reset_index())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", nargs="+", type=Path, help="CSV files of generated positions")
    parser.add_argument("--output", type=Path, default=None, help="optional new CSV for each puzzle's score")
    args = parser.parse_args()

    if args.output is not None and args.output.exists():
        raise SystemExit(f"ERROR: {args.output} already exists. Use a new output path.")
    if not os.environ.get("PUZZLENET_REPO"):
        raise SystemExit("ERROR: set PUZZLENET_REPO to your copy of the PuzzleNet repo (see the top of this script)")

    # Check every file before scoring
    results, seen = {}, {}
    for path in args.csv:
        if not path.is_file():
            raise SystemExit(f"ERROR: {path} not found")
        settings_file = settings_path(path)
        settings = json.loads(settings_file.read_text(encoding="utf-8")) if settings_file.exists() else None
        # Two files with the same settings can contain the same positions, which would be counted twice
        identity = json.dumps(settings, sort_keys=True) if settings is not None else str(path.resolve())
        if identity in seen:
            raise SystemExit(f"ERROR: {seen[identity]} and {path} are the same file or have the same settings. "
                             "Include only one.")
        seen[identity] = path
        key, label = describe(path, settings)
        results.setdefault(key, (label, []))[1].append((path, load_results(path)))

    from puzzlenet_reward import PuzzleNetRating
    predictor = PuzzleNetRating()

    # Labels leave out some settings, so number any that are the same
    labels = [label for label, _ in results.values()]
    rng = np.random.default_rng(0)
    overall, details, all_scored = [], [], []
    for i, (label, files) in enumerate(results.values(), start=1):
        if labels.count(label) > 1:
            label = f"{label} (group {i}: {files[0][0].name})"
        n_positions = n_unique = 0
        parts = []
        for path, df in files:
            unique = df["is_puzzle"].eq(True)
            n_positions += len(df)
            n_unique += int(unique.sum())
            part = df.loc[unique & df["main_line"].notna(), ["target_rating", "fen", "main_line"]].copy()
            part["predicted_rating"] = predictor(part["fen"].tolist(), part["main_line"].tolist()).numpy()
            part["predicted_sd"] = predictor.last_sd.numpy()
            part.insert(0, "file", str(path))
            part.insert(0, "group", label)
            parts.append(part)
        scored = pd.concat(parts, ignore_index=True)
        failed = int(scored["predicted_rating"].isna().sum())
        if failed:
            print(f"WARNING: PuzzleNet couldn't score {failed} puzzles in {label}; they're left out", file=sys.stderr)
        scored = scored.dropna(subset=["predicted_rating"])
        scored["error"] = scored["predicted_rating"] - scored["target_rating"]
        scored["abs_error"] = scored["error"].abs()

        overall.append({"group": label, "positions": n_positions, "unique": n_unique, "scored": len(scored),
                        "scored%": 100 * len(scored) / n_positions, **summarize(scored, rng)})
        details.append((label, by_target(scored)))
        all_scored.append(scored)

    print("=== Overall (error = predicted - target) ===")
    for row in overall:
        print(f"\n{row['group']}")
        print(f"  positions {row['positions']} | unique {row['unique']} | scored {row['scored']} ({row['scored%']:.1f}%)")
        print(f"  MAE {row['MAE']:.0f} +/- {row['MAE_95CI']:.0f} | RMSE {row['RMSE']:.0f} | bias {row['bias']:+.0f} | "
              f"within {REWARD_WIDTH}: {row['within500%']:.1f}% | mean r_ELO {row['r_ELO']:.3f} | "
              f"Spearman {row['spearman']:.3f}")
        print(f"  shuffled targets: MAE {row['shuffled_MAE']:.0f} | within {REWARD_WIDTH}: "
              f"{row['shuffled_within500%']:.1f}%")
        if row["scored"] < 100:
            print("  NOTE: fewer than 100 puzzles were scored, so this only checks that scoring works")

    print("\n=== By target rating (mean_predicted should rise with the target) ===")
    for label, table in details:
        print(f"\n{label}")
        print(table.round(0).to_string(index=False) if len(table) else "  nothing scored")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        pd.concat(all_scored, ignore_index=True).to_csv(args.output, index=False)
        print(f"\nSaved each puzzle's score to {args.output}")


if __name__ == "__main__":
    main()
