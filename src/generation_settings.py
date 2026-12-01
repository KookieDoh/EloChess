"""Checks shared by generate_positions.py and evaluate_checkpoints.py."""

import json
import os
from pathlib import Path


def generation_settings(args, checkpoint_path):
    """Settings that change which positions are generated. n_fens and batch_size are left out, so an unseeded CSV
    can still be extended or continued with a different batch size."""
    return {
        # e.g. supervised/elo_only_sft/model_0050000.pt (the same on every machine)
        "checkpoint": "/".join(Path(checkpoint_path).absolute().parts[-3:]),
        "guidance_scale": args.guidance_scale,
        "target_rating": args.target_rating,
        "seed": args.seed,
        "temperature": args.temperature,
        "steps": args.steps,
        "context_dataset": args.context_dataset,
        "dataset_dir": args.dataset_dir,
        "generate_move_last": args.generate_move_last,
    }


def settings_path(csv_path):
    csv_path = Path(csv_path)
    return csv_path.with_name(csv_path.name + ".settings.json")


def check_output(csv_path, settings, n_fens):
    """Stop if adding to an existing CSV would mix settings or repeat seeded positions. Doesn't write anything."""
    csv_path = Path(csv_path)
    if not csv_path.exists() or os.path.getsize(csv_path) == 0:
        return

    path = settings_path(csv_path)
    if not path.exists():
        raise SystemExit(f"ERROR: {csv_path} already exists, but {path.name} doesn't, so its settings can't be checked. "
                         "Use a new output path.")
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved != settings:
        changes = [f"{key}: {saved.get(key)!r} in the file, {settings.get(key)!r} now"
                   for key in sorted(saved.keys() | settings.keys()) if saved.get(key) != settings.get(key)]
        raise SystemExit(f"ERROR: {csv_path} was generated with different settings ({'; '.join(changes)}). "
                         "Use a new output path.")

    if settings["seed"] is not None:
        with open(csv_path, "r", encoding="utf-8") as f:
            existing_count = max(0, sum(1 for _ in f) - 1)
        if existing_count < n_fens:
            raise SystemExit(f"ERROR: {csv_path} has {existing_count}/{n_fens} positions. The seed would restart the "
                             "random sequence and could repeat positions, so seeded runs can't be resumed or extended. "
                             "Delete the CSV and start again, or use a new output path.")


def save_settings(csv_path, settings):
    settings_path(csv_path).write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
