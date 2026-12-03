"""Sweep CFG x classifier guidance for an Elo-only model at fixed target ratings (one GPU, e.g. AWS EC2).

Writes one CSV per (target, cfg, cg) to src/Generate_positions/<output_dir>/target{T}_cfg{W}_cg{S}.csv with the same
first columns as generate_positions.py (fen, best_move, target_rating). Stockfish metrics are added afterwards by
src/scripts/evaluation/recompute_evaluations.py, and rating accuracy by rating_eval.py.

Every setting starts from the same random seed, and all of them use the uncompiled sampler (sample_guided), so
differences between settings come from the guidance, not from the noise or from compilation.
guidance.py must sit next to this file. Existing CSVs are skipped, so the same command resumes an interrupted sweep.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # src/
sys.path.insert(0, str(Path(__file__).resolve().parent))       # guidance.py

import argparse
import itertools
from time import perf_counter

import pandas as pd
import torch

from MaskedDiffusion.model import MaskedDiffusion
from tokenization.tokenization import scale_ratings, tokens_to_fen, tokens_to_move, unscale_ratings

parser = argparse.ArgumentParser()
parser.add_argument("--run_type", choices=["supervised", "rl"], required=True)
parser.add_argument("--run_name", required=True)
parser.add_argument("--checkpoint_name", required=True)
parser.add_argument("--output_dir", required=True, help="folder inside src/Generate_positions/")
parser.add_argument("--prompts", choices=["fixed", "test"], default="fixed",
                    help="fixed: the --targets below; test: target ratings drawn from the test set like generate_positions.py "
                         "(use this for rows next to your other results; every setting gets the same prompts)")
parser.add_argument("--dataset_dir", default="with_best_move_sft", help="src/dataset/<dir>/testset.pt for --prompts test")
parser.add_argument("--targets", type=float, nargs="+", default=[1000, 1400, 1800, 2200])
parser.add_argument("--cfg_scales", type=float, nargs="+", default=[1.0], help="CFG guidance_scale (1 = off)")
parser.add_argument("--cg_scales", type=float, nargs="+", default=[0.0], help="classifier guidance scale (0 = off)")
parser.add_argument("--n_per_config", type=int, default=1000)
parser.add_argument("--batch_size", type=int, default=500)
parser.add_argument("--steps", type=int, default=256)
parser.add_argument("--temperature", type=float, default=1.0)
parser.add_argument("--generate_move_last", action="store_true")
parser.add_argument("--classifier_checkpoint", default=None, help="best_*.pt from the GlickFormer notebook")
parser.add_argument("--classifier_sigma", type=float, default=250.0)
parser.add_argument("--classifier_mode", choices=["masked", "soft"], default="masked")
parser.add_argument("--classifier_max_masked_frac", type=float, default=0.9)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

torch.set_float32_matmul_precision("high")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
base_path = Path("./src")

checkpoint = torch.load(base_path / "runs" / args.run_type / args.run_name / args.checkpoint_name,
                        map_location="cpu", weights_only=False)
config = checkpoint["config"]
assert config.use_context and getattr(config, "elo_only", False), "this sweep is for Elo-only models"
model = MaskedDiffusion(config)
model.load_state_dict({k.removeprefix("module.").removeprefix("_orig_mod."): v for k, v in checkpoint["model"].items()})
model.to(device).eval()
if any(c > 0 for c in args.cfg_scales if c != 1.0):
    assert getattr(config, "cond_drop", 0) > 0, "CFG needs a model trained with --cond_drop > 0"

classifier = None
if any(s > 0 for s in args.cg_scales):
    assert args.classifier_checkpoint, "--classifier_checkpoint is required when a cg scale is above 0"
    from guidance import RatingClassifierGuidance, load_rating_classifier
    classifier = load_rating_classifier(args.classifier_checkpoint, device)

out_dir = base_path / "Generate_positions" / args.output_dir
out_dir.mkdir(parents=True, exist_ok=True)

if args.prompts == "test":
    dataset = torch.load(base_path / "dataset" / args.dataset_dir / "testset.pt", weights_only=False, map_location="cpu")
    picks = torch.randint(0, len(dataset), (args.n_per_config,), generator=torch.Generator().manual_seed(args.seed)).tolist()
    test_scaled = torch.stack([torch.as_tensor(dataset[i][3]) for i in picks]).float()    # item[3] = scaled rating
    groups = [("test", None)]
else:
    groups = [(f"target{t:g}", float(t)) for t in args.targets]

for (label, target), cfg, cg in itertools.product(groups, args.cfg_scales, args.cg_scales):
    path = out_dir / f"{label}_cfg{cfg:g}_cg{cg:g}.csv"
    if path.exists():
        print(f"skip {path.name} (exists)", flush=True)
        continue

    torch.manual_seed(args.seed)                      # same noise for every setting
    guidance = None
    if cg > 0:
        net, mean, std = classifier
        guidance = RatingClassifierGuidance(net, mean, std, config.mask_token, scale=cg, sigma=args.classifier_sigma,
                                            max_masked_frac=args.classifier_max_masked_frac, mode=args.classifier_mode)

    start, rows, done = perf_counter(), [], 0
    while done < args.n_per_config:
        b = min(args.batch_size, args.n_per_config - done)
        if target is None:
            ratings = test_scaled[done:done + b].to(device)
            row_targets = unscale_ratings(ratings.cpu()).tolist()
        else:
            ratings = scale_ratings(torch.full((b,), float(target))).to(device=device, dtype=torch.float32)
            row_targets = [float(target)] * b
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
            tokens = model.sample_guided(None, ratings, batch_size=b, steps=args.steps, temperature=args.temperature,
                                         generate_move_last=args.generate_move_last, guidance_scale=cfg,
                                         classifier_guidance=guidance)
        tokens = tokens.cpu()
        for i in range(b):
            fen = move = None
            try:
                fen = tokens_to_fen(tokens[i, :config.fen_length])
                if config.predict_moves:
                    move = tokens_to_move(tokens[i, config.fen_length:])
            except Exception:
                pass
            rows.append({"target_themes": None, "target_rating": float(row_targets[i]), "fen": fen, "best_move": move,
                         "cfg_scale": cfg, "classifier_scale": cg})
        done += b
        print(f"{path.name}: {done}/{args.n_per_config} ({perf_counter() - start:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(path, index=False)
