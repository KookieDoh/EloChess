#!/usr/bin/env python3
"""Summarize chess-puzzle generation CSV files in a folder.

For each CSV, this script reports:
  * Legal (%)  = mean(is_legal) over all generated positions
  * Unique (%) = mean(is_puzzle) over all generated positions
  * CI (%)     = counter-intuitive unique puzzles / all unique puzzles
  * Elo MAE    = mean(abs(predicted_rating - target_rating))

The generation CSVs do not necessarily contain predicted ratings. In that case,
Elo MAE is left blank and a warning explains what column must be added.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Iterable

import pandas as pd


PREDICTION_COLUMN_CANDIDATES = (
    "predicted_rating",
    "predicted_elo",
    "rating_prediction",
    "elo_prediction",
    "estimated_rating",
    "estimated_elo",
)


def parse_bool_series(series: pd.Series) -> pd.Series:
    """Convert common Boolean representations while preserving missing values."""
    if pd.api.types.is_bool_dtype(series.dtype):
        return series.astype("boolean")

    normalized = series.astype("string").str.strip().str.lower()
    mapping = {
        "true": True,
        "false": False,
        "1": True,
        "0": False,
        "yes": True,
        "no": False,
    }
    converted = normalized.map(mapping)

    invalid = series.notna() & converted.isna()
    if invalid.any():
        examples = sorted(series.loc[invalid].astype(str).unique())[:5]
        raise ValueError(f"unrecognized Boolean values: {examples}")

    return converted.astype("boolean")


def percentage(series: pd.Series) -> tuple[int, int, float, float]:
    """Return positive count, denominator, percentage, and approximate 95% CI margin."""
    evaluated = series.dropna().astype(bool)
    n = len(evaluated)
    if n == 0:
        return 0, 0, math.nan, math.nan

    positive = int(evaluated.sum())
    proportion = positive / n
    pct = 100.0 * proportion
    margin_95 = 196.0 * math.sqrt(proportion * (1.0 - proportion) / n)
    return positive, n, pct, margin_95


def constant_or_mixed(series: pd.Series):
    values = pd.to_numeric(series, errors="coerce").dropna().unique()
    if len(values) == 0:
        return math.nan
    if len(values) == 1:
        return float(values[0])
    return "mixed"


def find_prediction_column(df: pd.DataFrame, requested: str | None) -> str | None:
    if requested:
        if requested not in df.columns:
            raise ValueError(f"requested prediction column {requested!r} is missing")
        return requested

    for candidate in PREDICTION_COLUMN_CANDIDATES:
        if candidate in df.columns:
            return candidate
    return None


def summarize_file(
    path: Path,
    prediction_column: str | None,
    elo_scope: str,
) -> tuple[dict, str | None]:
    df = pd.read_csv(path)

    required = {"is_legal", "is_puzzle", "counter_intuitive", "target_rating"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"missing required columns: {', '.join(missing)}")

    legal = parse_bool_series(df["is_legal"])
    unique = parse_bool_series(df["is_puzzle"])
    counter_intuitive = parse_bool_series(df["counter_intuitive"])

    legal_count, legal_n, legal_pct, legal_95ci = percentage(legal)
    unique_count, unique_n, unique_pct, unique_95ci = percentage(unique)

    # Match colab_eval_sft.ipynb exactly: CI is the percentage of unique
    # positions that are also counter-intuitive. Missing CI values for unique
    # positions count as False, so the denominator remains all unique puzzles.
    unique_mask = unique.fillna(False).astype(bool)
    ci_among_unique = counter_intuitive.loc[unique_mask].fillna(False)
    ci_count, ci_n, ci_pct, ci_95ci = percentage(ci_among_unique)

    pred_col = find_prediction_column(df, prediction_column)
    elo_mae = math.nan
    elo_n = 0
    warning = None

    if pred_col is None:
        warning = (
            "no predicted-rating column found; Elo MAE is unavailable. "
            "Add a 'predicted_rating' column or pass --prediction-column NAME."
        )
    else:
        target = pd.to_numeric(df["target_rating"], errors="coerce")
        predicted = pd.to_numeric(df[pred_col], errors="coerce")
        eligible = target.notna() & predicted.notna()

        if elo_scope == "legal":
            eligible &= legal.fillna(False).astype(bool)
        elif elo_scope == "unique":
            eligible &= unique.fillna(False).astype(bool)

        errors = (predicted.loc[eligible] - target.loc[eligible]).abs()
        elo_n = len(errors)
        if elo_n:
            elo_mae = float(errors.mean())
        else:
            warning = f"column {pred_col!r} exists, but no rows satisfy Elo scope {elo_scope!r}"

    result = {
        "file": path.name,
        "target_rating": constant_or_mixed(df["target_rating"]),
        "guidance_scale": (
            constant_or_mixed(df["guidance_scale"])
            if "guidance_scale" in df.columns
            else math.nan
        ),
        "n_generated": len(df),
        "legal_count": legal_count,
        "legal_n": legal_n,
        "legal_pct": legal_pct,
        "legal_95ci": legal_95ci,
        "unique_count": unique_count,
        "unique_n": unique_n,
        "unique_pct": unique_pct,
        "unique_95ci": unique_95ci,
        "ci_count": ci_count,
        "ci_n": ci_n,
        "ci_pct": ci_pct,
        "ci_95ci": ci_95ci,
        "elo_mae": elo_mae,
        "elo_n": elo_n,
        "prediction_column": pred_col or "",
    }
    return result, warning


def csv_files(folder: Path, recursive: bool) -> Iterable[Path]:
    iterator = folder.rglob("*") if recursive else folder.iterdir()
    return sorted(p for p in iterator if p.is_file() and p.suffix.lower() == ".csv")


def display_table(summary: pd.DataFrame) -> None:
    def with_ci(row, metric):
        pct = row[f"{metric}_pct"]
        margin = row[f"{metric}_95ci"]
        if pd.isna(pct):
            return "N/A"
        return f"{pct:.2f} ± {margin:.2f}"

    view = summary[["file", "target_rating", "guidance_scale", "n_generated", "elo_mae", "elo_n"]].copy()
    view["Legal (%)"] = summary.apply(lambda row: with_ci(row, "legal"), axis=1)
    view["Unique (%)"] = summary.apply(lambda row: with_ci(row, "unique"), axis=1)
    view["CI of unique (%)"] = summary.apply(lambda row: with_ci(row, "ci"), axis=1)
    view["Elo MAE"] = pd.to_numeric(view.pop("elo_mae"), errors="coerce").round(2)
    view = view[["file", "target_rating", "guidance_scale", "n_generated",
                 "Legal (%)", "Unique (%)", "CI of unique (%)", "Elo MAE", "elo_n"]]
    print(view.to_string(index=False, na_rep="N/A"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="folder containing generation CSV files")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="summary CSV path (default: FOLDER/cfg_metrics_summary.csv)",
    )
    parser.add_argument(
        "--prediction-column",
        default=None,
        help="column containing predicted puzzle ratings; otherwise auto-detected",
    )
    parser.add_argument(
        "--elo-scope",
        choices=("all", "legal", "unique"),
        default="unique",
        help="rows used for Elo MAE (default: unique puzzles only)",
    )
    parser.add_argument("--recursive", action="store_true", help="scan subfolders too")
    args = parser.parse_args()

    folder = args.folder.expanduser().resolve()
    if not folder.is_dir():
        parser.error(f"not a folder: {folder}")

    output = (
        args.output.expanduser().resolve()
        if args.output
        else folder / "cfg_metrics_summary.csv"
    )

    files = [p for p in csv_files(folder, args.recursive) if p.resolve() != output]
    if not files:
        print(f"No CSV files found in {folder}", file=sys.stderr)
        return 1

    rows = []
    for path in files:
        try:
            result, warning = summarize_file(path, args.prediction_column, args.elo_scope)
            rows.append(result)
            if warning:
                print(f"Warning [{path.name}]: {warning}", file=sys.stderr)
        except Exception as exc:
            print(f"Skipping {path.name}: {exc}", file=sys.stderr)

    if not rows:
        print("No compatible generation CSV files were found.", file=sys.stderr)
        return 1

    summary = pd.DataFrame(rows).sort_values(
        ["guidance_scale", "target_rating", "file"], na_position="last"
    )
    display_table(summary)
    summary.to_csv(output, index=False)
    print(f"\nSaved detailed summary to: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
