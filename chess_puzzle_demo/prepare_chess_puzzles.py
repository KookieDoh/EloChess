"""Combine puzzle CSV files into the format used by chess_puzzle_player.py.

Example:
    python prepare_chess_puzzles.py first.csv second.csv -o chess_puzzles.csv
"""

import argparse
import csv
from pathlib import Path


OUTPUT_COLUMNS = ("fen", "main_line", "target_rating")


def process_csvs(input_paths: list[Path], output_path: Path) -> tuple[int, int]:
    rows_read = 0
    rows_written = 0

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as output_file:
        writer = csv.DictWriter(output_file, fieldnames=OUTPUT_COLUMNS)
        writer.writeheader()

        for input_path in input_paths:
            with input_path.open(newline="", encoding="utf-8-sig") as input_file:
                reader = csv.DictReader(input_file)
                missing = set(OUTPUT_COLUMNS) - set(reader.fieldnames or [])
                if missing:
                    names = ", ".join(sorted(missing))
                    raise ValueError(f"{input_path} is missing required columns: {names}")

                for row in reader:
                    rows_read += 1
                    main_line = (row.get("main_line") or "").strip()
                    if not main_line:
                        continue

                    fen = (row.get("fen") or "").strip()
                    rating = (row.get("target_rating") or "").strip()
                    if not fen or not rating:
                        raise ValueError(
                            f"{input_path}: row {reader.line_num} has a main line "
                            "but is missing FEN or target_rating"
                        )

                    # Confirm the rating is numeric while preserving its CSV text.
                    float(rating)
                    writer.writerow(
                        {
                            "fen": fen,
                            "main_line": " ".join(main_line.split()),
                            "target_rating": rating,
                        }
                    )
                    rows_written += 1

    return rows_read, rows_written


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Combine puzzle CSVs and keep rows with a non-empty main_line."
    )
    parser.add_argument("inputs", nargs="+", type=Path, help="Source CSV files")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("chess_puzzles.csv"),
        help="Output CSV path (default: chess_puzzles.csv)",
    )
    args = parser.parse_args()

    rows_read, rows_written = process_csvs(args.inputs, args.output)
    print(f"Read {rows_read:,} rows.")
    print(f"Wrote {rows_written:,} puzzles to {args.output.resolve()}.")


if __name__ == "__main__":
    main()
