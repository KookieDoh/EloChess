"""Build the results table (Model | Legal | Unique | CI | Elo MAE, each with a 95% interval) from evaluated CSVs.

Input CSVs are the ones written by generate_guided.py (or generate_positions.py / evaluate_checkpoints.py) AFTER
recompute_evaluations.py has added is_legal, is_puzzle, counter_intuitive and main_line.

    python src/scripts/evaluation/make_results_table.py \
        --sweep src/Generate_positions/cfg_sweep_test --sweep src/Generate_positions/cg_sweep_test \
        --model "Theme & Elo SFT=src/Generate_positions/final_model/theme_elo_sft" \
        --out results_table.md

Conventions (inferred from the numbers in the existing table, so please confirm them with whoever produced it):
  * Legal % and Unique % are shares of ALL generated puzzles; CI % is the share of the UNIQUE puzzles that are
    counter-intuitive (--ci_base all changes this). Intervals are 95% Wald: 1.96 * sqrt(p(1-p)/n).
    These match the table's +/- values for n ~ 20,000 generated puzzles.
  * Elo MAE is the mean absolute difference between PuzzleNet's predicted rating (position + Stockfish solution line)
    and the requested rating, over puzzles that are legal AND unique. Its +/- is 1.96 * sd / sqrt(n). If the other rows
    used a different rating predictor, pass their CSVs through --model here so every row uses the same one.
  * --sweep: one row per (cfg, cg) setting found in the folder (all target ratings pooled).
  * --model "Label=path": path is a folder of CSVs, a single CSV, or a glob; all matching CSVs are pooled into one row.
"""
import argparse
import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

NAME_RE = re.compile(r"(?:target[\d.]+|test)_cfg([\d.]+)_cg([\d.]+)\.csv")
NEEDED = ["fen", "target_rating", "is_legal", "is_puzzle", "counter_intuitive", "main_line"]


def sweep_label(cfg, cg, base):
    name = base if cfg == 1 else f"Elo CFG (w={cfg:g})"
    return name if cg == 0 else f"{name} + CG (s={cg:g})"


def read_pool(paths):
    frames = []
    for p in paths:
        df = pd.read_csv(p)
        missing = [c for c in NEEDED if c not in df.columns]
        if missing:
            sys.exit(f"{p} has no {missing}: run src/scripts/evaluation/recompute_evaluations.py on it first")
        frames.append(df[NEEDED])
    return pd.concat(frames, ignore_index=True)


def as_bool(col):
    return col.fillna(False).astype(bool)


def prop(k, n):
    """percent and 95% Wald half-width in percentage points"""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    return 100 * p, 196 * np.sqrt(p * (1 - p) / n)


def compute_row(df, predictor=None, ci_base="unique"):
    legal, unique = as_bool(df["is_legal"]), as_bool(df["is_puzzle"])
    ci = as_bool(df["counter_intuitive"])
    n = len(df)
    out = {"n": n, "n_unique": int(unique.sum())}
    out["legal"], out["legal_pm"] = prop(int(legal.sum()), n)
    out["unique"], out["unique_pm"] = prop(int(unique.sum()), n)
    if ci_base == "unique":
        out["ci"], out["ci_pm"] = prop(int((ci & unique).sum()), int(unique.sum()))
    else:
        out["ci"], out["ci_pm"] = prop(int(ci.sum()), n)
    out["mae"] = out["mae_pm"] = out["within250_all"] = float("nan")
    out["n_mae"] = 0
    if predictor is not None:
        valid = legal & unique & df["main_line"].notna()
        if valid.any():
            pred = np.asarray(predictor(df.loc[valid, "fen"].tolist(), df.loc[valid, "main_line"].tolist()), dtype=float)
            err = np.abs(pred - df.loc[valid, "target_rating"].to_numpy(float))
            err = err[~np.isnan(err)]
            if len(err) > 1:
                out["mae"], out["mae_pm"] = float(err.mean()), float(1.96 * err.std(ddof=1) / np.sqrt(len(err)))
                out["n_mae"] = len(err)
                out["within250_all"] = 100.0 * float((err <= 250).sum()) / n
    return out


def fmt(value, pm, digits=2):
    return "–" if np.isnan(value) else f"{value:.{digits}f} ± {pm:.{digits}f}"


def to_markdown(table, show_n, extra):
    cols = ["Model", "Legal (%)", "Unique (%)", "CI (%)", "Elo MAE"] + (["Elo ±250 (%)"] if extra else []) \
        + (["n", "n unique", "n MAE"] if show_n else [])
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for label, r in table:
        cells = [label, fmt(r["legal"], r["legal_pm"]), fmt(r["unique"], r["unique_pm"]), fmt(r["ci"], r["ci_pm"]),
                 fmt(r["mae"], r["mae_pm"], 0)]
        if extra:
            cells.append("–" if np.isnan(r["within250_all"]) else f"{r['within250_all']:.2f}")
        if show_n:
            cells += [str(r["n"]), str(r["n_unique"]), str(r["n_mae"])]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep", action="append", default=[], help="folder written by generate_guided.py (repeatable)")
    ap.add_argument("--model", action="append", default=[], help='"Label=folder|csv|glob" (repeatable)')
    ap.add_argument("--base_name", default="Elo SFT", help="label for the cfg=1, cg=0 row of a sweep")
    ap.add_argument("--ci_base", choices=["unique", "all"], default="unique")
    ap.add_argument("--no_rating", action="store_true", help="skip Elo MAE (no PuzzleNet needed)")
    ap.add_argument("--show_n", action="store_true")
    ap.add_argument("--extra", action="store_true", help="add the share of ALL puzzles within 250 rating points")
    ap.add_argument("--out", default=None, help="write <out> (markdown) and <out stem>.csv")
    args = ap.parse_args()

    predictor = None
    if not args.no_rating:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))   # puzzlenet_reward.py
        from puzzlenet_reward import PuzzleNetRating
        predictor = PuzzleNetRating()

    groups = []                                          # (label, [csv paths])
    for spec in args.model:
        if "=" not in spec:
            sys.exit(f'--model needs "Label=path", got {spec!r}')
        label, path = spec.split("=", 1)
        p = Path(path)
        paths = sorted(p.glob("*.csv")) if p.is_dir() else [Path(x) for x in sorted(glob.glob(path))]
        if not paths:
            sys.exit(f"no CSVs found for {spec!r}")
        groups.append((label.strip(), paths))
    seen = {label for label, _ in groups}
    for folder in args.sweep:
        by_setting = {}
        for p in sorted(Path(folder).glob("*.csv")):
            m = NAME_RE.fullmatch(p.name)
            if m:
                by_setting.setdefault((float(m.group(1)), float(m.group(2))), []).append(p)
        if not by_setting:
            sys.exit(f"no *_cfg*_cg*.csv files in {folder}")
        for (cfg, cg), paths in sorted(by_setting.items()):
            label = sweep_label(cfg, cg, args.base_name)
            if label in seen:
                print(f"note: {label!r} already present, skipping the copy in {folder}", file=sys.stderr)
                continue
            seen.add(label)
            groups.append((label, paths))

    table = []
    for label, paths in groups:
        print(f"{label}: {len(paths)} file(s)", file=sys.stderr)
        table.append((label, compute_row(read_pool(paths), predictor, args.ci_base)))

    md = to_markdown(table, args.show_n, args.extra)
    print(md)
    if args.out:
        out = Path(args.out)
        out.write_text(md + "\n")
        pd.DataFrame([{"model": label, **r} for label, r in table]).to_csv(out.with_suffix(".csv"), index=False)
        print(f"\nwrote {out} and {out.with_suffix('.csv')}", file=sys.stderr)


if __name__ == "__main__":
    main()
