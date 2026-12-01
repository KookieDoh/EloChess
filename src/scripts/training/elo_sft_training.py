"""
Elo-only counterpart of supervised_training.py (in the same directory). Like the original, it trains the
masked diffusion model from scratch on the Lichess puzzle dataset, but conditions only on the puzzle rating
(config.elo_only=True, so no theme embedding is created or used). This matches the original pipeline
(supervised from scratch -> RL), with Elo conditioning in place of theme + rating conditioning.

Differences from supervised_training.py:
- config.elo_only=True (rating is the only cross-attention context token)
- conditioning dropout (--cond_drop): with that probability the rating embedding is replaced by a learned null
  embedding, so the model also learns the unconditional distribution (prep for classifier-free guidance; see Config.py)
- drop_elo is passed to the forward pass to tell the model when to use the null Elo embedding
- lr, n_steps, save_interval, batch_size and predict_moves are command-line arguments instead of hardcoded

Use --conditioning to train the comparison models with the same code and settings: "elo" (default, rating only),
"theme" (themes only) or "theme_elo" (themes and rating, like the original).
"""

import sys
from pathlib import Path

# Keep src imports available when this file is launched directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import SequentialLR, LinearLR, CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data.distributed import DistributedSampler
from torch.nn.parallel import DistributedDataParallel
from torch.distributed import init_process_group, destroy_process_group, all_reduce, ReduceOp

from datetime import datetime
import os
import argparse

from MaskedDiffusion.model import MaskedDiffusion
from Config import Config
from tokenization.tokenization import tokens_to_fen, tokens_to_move, scale_ratings

import queue
from joblib import Parallel, delayed
from chess.engine import SimpleEngine
from metrics.themes import legal, get_unique_puzzle_from_fen, counter_intuitive

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--distributed", action="store_true")
    parser.add_argument("--checkpoint_name", type=str, default=None)
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--n_evaluation_positions", type=int, default=50000)
    parser.add_argument("--evaluation_interval", type=int, default=100_000)
    # parser.add_argument("--cond_drop", type=float, default=0.1)
    # parser.add_argument("--lr", type=float, default=1e-5)
    # parser.add_argument("--n_steps", type=int, default=10000)
    # parser.add_argument("--save_interval", type=int, default=1000)
    # parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--cond_drop", type=float, default=0.1)
    parser.add_argument("--conditioning", choices=["elo", "theme", "theme_elo"], default="elo", help="inputs the model uses: rating, themes, or both")
    parser.add_argument("--lr", type=float, default=3e-4) # used by supervised_training.py
    parser.add_argument("--n_steps", type=int, default=2_000_000)
    parser.add_argument("--save_interval", type=int, default=100_000)
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--predict_moves", action="store_true")
    parser.add_argument("--dataset_dir", type=str, default="with_best_move", help="folder under src/dataset/ holding trainset.pt and testset.pt")
    parser.add_argument("--grad_accum_steps", type=int, default=1, help="split each batch into this many micro-batches: same effective batch size, less GPU memory")

    parser.add_argument("--validation_batch_size", type=int, default=None)
    parser.add_argument("--generation_batch_size", type=int, default=1024)
    parser.add_argument("--skip_initial_eval", action="store_true")
    parser.add_argument("--require_cfg", action="store_true")

    args = parser.parse_args()
    if args.conditioning == "theme" and args.cond_drop != 0:
        parser.error("--conditioning theme needs --cond_drop 0, because --cond_drop only drops the rating")
    distributed = args.distributed
    continue_from_checkpoint = args.checkpoint_name != None

    base_path = Path("./src")
    
    run_name = args.run_name
    if not run_name:
        run_name = datetime.now().strftime("%Y%m%d-%H%M%S")
    logging_path = base_path / "runs" / "supervised" / run_name

    # ====================== LOAD CHECKPOINT AND CONFIG ======================
    # Trained from scratch like supervised_training.py; when resuming, the config comes from the checkpoint
    if continue_from_checkpoint:
        checkpoint = torch.load(logging_path / args.checkpoint_name, map_location="cpu", weights_only=False)
        config = checkpoint["config"]
        if getattr(config, "elo_only", False):
            saved_conditioning = "elo"
        else:
            saved_conditioning = "theme" if getattr(config, "theme_only", False) else "theme_elo"
        if saved_conditioning != args.conditioning:
            parser.error(f"this run uses --conditioning {saved_conditioning}, not {args.conditioning}. Use a new --run_name to change it")
    else:
        config = Config(
            train_logging_interval=10, validation_interval=10_000,
            n_steps=args.n_steps, save_interval=args.save_interval,
            batch_size=args.batch_size, lr=args.lr,
            predict_moves=args.predict_moves,
            use_context=True, elo_only=args.conditioning == "elo", theme_only=args.conditioning == "theme",
            cond_drop=args.cond_drop,
        )

    if args.require_cfg and not (config.use_context and getattr(config, "elo_only", False) and 0 < config.cond_drop < 1):
        parser.error("--require_cfg needs Elo-only conditioning and 0 < cond_drop < 1")

    # ====================== DEVICE ======================
    if distributed:
        assert torch.cuda.is_available()
        local_rank = int(os.environ["SLURM_PROCID"])
        rank = local_rank  # should be something different with multiple nodes
        world_size = int(os.environ["SLURM_NTASKS"])

        os.environ["MASTER_ADDR"] = "localhost"
        os.environ["MASTER_PORT"] = "12355"
        init_process_group(backend="nccl", rank=rank, world_size=world_size)
        device = f"cuda:{local_rank}"
        torch.cuda.set_device(device)
        master_process = rank == 0
    else:
        rank = 0
        local_rank = 0
        world_size = 1
        master_process = True
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    device_type = "cuda" if device.startswith("cuda") else "cpu"
    device = torch.device(device)

    # ====================== SEED AND PRECISION ======================
    torch.manual_seed(rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(rank)
    torch.set_float32_matmul_precision("high")

    # ====================== LOGGING ======================
    if master_process:
        logging_path.mkdir(parents=True, exist_ok=True)
        train_writer = SummaryWriter(logging_path / "train")
        validation_writer = SummaryWriter(logging_path / "validation")

        if not continue_from_checkpoint:
            import yaml
            hparams = {
                "predict_moves": config.predict_moves,
                "masking_schedule": config.schedule,
                "n_heads": config.n_heads,
                "n_layers": config.n_layers,
                "embed_dim": config.embed_dim,
                "lr": config.lr,
                "weight_decay": config.weight_decay,
                "batch_size": config.batch_size,
                "n_steps": config.n_steps,
                "use_context": config.use_context,
                "elo_only": config.elo_only,
                "theme_only": config.theme_only,
                "cond_drop": config.cond_drop,
            }
            with open(logging_path / "config.yml", "w") as f:
                yaml.dump(hparams, f)

    # ====================== DATASET ======================
    dataset_path = base_path / "dataset"
    trainset = torch.load(dataset_path / args.dataset_dir / "trainset.pt", weights_only=False, map_location="cpu")
    testset = torch.load(dataset_path / args.dataset_dir / "testset.pt", weights_only=False, map_location="cpu")
    trainsampler = DistributedSampler(trainset, shuffle=True, rank=rank, num_replicas=world_size) if distributed else None
    validationsampler = DistributedSampler(testset, shuffle=True, rank=rank, num_replicas=world_size) if distributed else None
    assert config.batch_size % world_size == 0
    local_batch_size = config.batch_size // world_size
    assert local_batch_size % args.grad_accum_steps == 0, "per-GPU batch size must be divisible by --grad_accum_steps"
    trainloader = DataLoader(trainset, batch_size=local_batch_size, shuffle=not distributed, sampler=trainsampler, num_workers=10 if distributed else 0, pin_memory=distributed)
    # validation runs without gradients, but scale it down with the micro-batch size too so it fits in memory
    validationloader = DataLoader(testset, batch_size=args.validation_batch_size or 8 * local_batch_size // args.grad_accum_steps,shuffle=not distributed, sampler=validationsampler, num_workers=10 if distributed else 0, pin_memory=distributed)

    # ====================== MODEL ======================
    model = MaskedDiffusion(config)  # only creates the embeddings this kind of conditioning needs
    if continue_from_checkpoint:
        state_dict = {k.removeprefix("module.").removeprefix("_orig_mod."): v for k, v in checkpoint["model"].items()}
        model.load_state_dict(state_dict)
    model.to(device=device)

    if distributed:
        model = DistributedDataParallel(model, device_ids=[local_rank])
    model = torch.compile(model)

    # ====================== OPTIMIZER ======================
    optimizer = AdamW(model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
    scheduler1 = LinearLR(optimizer, start_factor=0.01, end_factor=1.0, total_iters=1000)
    scheduler2 = CosineAnnealingLR(optimizer, T_max=config.n_steps, eta_min=0.1 * config.lr)
    lr_scheduler = SequentialLR(optimizer, schedulers=[scheduler1, scheduler2], milestones=[1000])
    if continue_from_checkpoint:
        if "lr_scheduler" in checkpoint:
            lr_scheduler.load_state_dict(checkpoint["lr_scheduler"])
            optimizer.load_state_dict(checkpoint["optimizer"])
        else:
            # Replay the schedule up to the checkpoint's step. Passing last_epoch to SequentialLR doesn't advance the
            # schedulers inside it, so the cosine decay would restart from 0 on every resume.
            for _ in range(checkpoint["step"]):
                lr_scheduler.step()
            scheduled_lrs = [group["lr"] for group in optimizer.param_groups]
            try:
                optimizer.load_state_dict(checkpoint["optimizer"])
            except Exception as e:
                pass
            # Loading the optimizer also restores its saved lr, which is off-schedule in checkpoints from runs that were
            # resumed before this fix. The cosine update builds on the current lr, so put the scheduled value back.
            for group, scheduled_lr in zip(optimizer.param_groups, scheduled_lrs):
                group["lr"] = scheduled_lr

    # ====================== LOSS FUNCTION ======================
    def compute_loss(model: MaskedDiffusion, fens, moves, themes=None, ratings=None, drop_elo=None):
        # could use the variance reduced version in rl.espo, but for supervised learning, this is good enough (variance is not a problem)
        tokens = torch.cat([fens, moves], dim=1) if config.predict_moves else fens
        batch_size = len(fens)
        t = (torch.rand(1) + torch.arange(1, batch_size + 1, 1) / batch_size) % 1
        if master_process:
            train_writer.add_scalars("t", {"min": t.min(), "max": t.max(), "mean": t.mean()}, step)
            train_writer.add_scalars("alpha_t", {"min": config.masking_schedule(t).min(), "max": config.masking_schedule(t).max(), "mean": config.masking_schedule(t).mean()}, step)
            train_writer.add_scalars("t_weight", {"min": config.masking_schedule.get_weight(t).min(), "max": config.masking_schedule.get_weight(t).max(), "mean": config.masking_schedule.get_weight(t).mean()}, step)
        alpha_t = config.masking_schedule(t).unsqueeze(1).to(device)

        random_mask = torch.rand(tokens.size(), device=device) < alpha_t
        masked_tokens = torch.where(random_mask, tokens, config.mask_token)

        if drop_elo is None and config.cond_drop and model.training:
            drop_elo = torch.rand(ratings.shape[0], device=ratings.device) < config.cond_drop
        with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
            if config.use_context:
                logits = model(masked_tokens, themes, ratings, drop_elo=drop_elo)
            else:
                logits = model(masked_tokens)
        unwrapped_model = model.module if distributed else model
        return unwrapped_model.elbo_loss(t, logits, tokens, masked_tokens)

    # ====================== VALIDATION ======================
    def write_logits(step):
        seq_len = config.fen_length + config.move_length if config.predict_moves else config.fen_length
        probs_sum = torch.zeros((seq_len, config.n_tokens), dtype=torch.float32, device=device)
        samples = torch.tensor(0, device=device)
        for validation_fen, validation_move, validation_theme, validation_rating in validationloader:
            validation_fen, validation_move, validation_theme, validation_rating = validation_fen.to(dtype=torch.long, device=device), validation_move.to(dtype=torch.long, device=device), validation_theme.to(dtype=torch.float32, device=device), validation_rating.to(dtype=torch.float32, device=device)
            tokens = torch.cat([validation_fen, validation_move], dim=1) if config.predict_moves else validation_fen
            with torch.no_grad():
                with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                    if config.use_context:
                        sub_logits = model(tokens, validation_theme, validation_rating)
                    else:
                        sub_logits = model(tokens)
                sub_probs = F.softmax(sub_logits, dim=2).to(dtype=torch.float32)
                probs_sum += sub_probs.sum(dim=0)
                samples += len(validation_fen)
        if distributed:
            all_reduce(probs_sum, op=ReduceOp.SUM)
            all_reduce(samples, op=ReduceOp.SUM)
        
        avg_probs = probs_sum / samples

        if master_process: validation_writer.add_image("Probabilities", avg_probs.unsqueeze(0), step)

    def write_fen(step):
        unwrapped_model = model.module if distributed else model
        if config.use_context:
            validation_themes = torch.zeros((config.n_validation_generations, config.n_themes), dtype=torch.float32, device=device)
            indices = torch.randint(0, config.n_themes, (config.n_validation_generations,))
            validation_themes[:, indices] = 1
            validation_ratings = scale_ratings(3000 * torch.rand(config.n_validation_generations, dtype=torch.float32, device=device) + 300)
            tokens = unwrapped_model.sample(validation_themes, validation_ratings, steps=512)
        else:
            tokens = unwrapped_model.sample(batch_size=config.n_validation_generations, steps=512)
        for generated_tokens in tokens:
            try:
                fen_str = tokens_to_fen(generated_tokens[:config.fen_length])
                if config.predict_moves:
                    move_str = tokens_to_move(generated_tokens[config.fen_length:])
                    if master_process: validation_writer.add_text("Generations/fen", f"{fen_str} move: {move_str}", step)
                else:
                    if master_process: validation_writer.add_text("Generations/fen", fen_str, step)
            except:
                pass

    def compute_validation_loss():
        total = torch.zeros(2, dtype=torch.float32, device=device)
        with torch.no_grad():
            for validation_fen, validation_move, validation_theme, validation_rating in validationloader:
                validation_fen, validation_move, validation_theme, validation_rating = validation_fen.to(dtype=torch.long, device=device), validation_move.to(dtype=torch.long, device=device), validation_theme.to(dtype=torch.float32, device=device), validation_rating.to(dtype=torch.float32, device=device)
                if config.use_context:
                    validation_loss = compute_loss(model, validation_fen, validation_move, validation_theme, validation_rating).sum()
                else:
                    validation_loss = compute_loss(model, validation_fen, validation_move, None, None).sum()
                total[0] += validation_loss.detach()
                total[1] += len(validation_fen)
        if distributed:
            all_reduce(total, op=ReduceOp.SUM)
        return total[0] / total[1]

    def write_validation_loss(step):
        validation_loss = compute_validation_loss()
        if master_process:
            validation_writer.add_scalar("Loss", validation_loss, step)

    def save_state():
        checkpoint_path = logging_path / f"model_{step:07d}.pt"
        base_model = model.module if distributed else model
        if hasattr(base_model, "_orig_mod"):
            base_model = base_model._orig_mod
        checkpoint = {
            "model": base_model.state_dict(),
            "config": config,
            "optimizer": optimizer.state_dict(),
            "lr_scheduler": lr_scheduler.state_dict(),
            "epoch": epoch,
            "step": step
        }
        torch.save(checkpoint, checkpoint_path)

    def evaluate_puzzles(step):
        if args.n_evaluation_positions == 0:
            return
        model.eval()
        local_n = args.n_evaluation_positions // world_size
        if rank == 0:
            local_n += args.n_evaluation_positions % world_size
        
        n_jobs = int(os.environ.get("SLURM_CPUS_PER_GPU", 1))
        stockfish_path = base_path / ".." / "Stockfish" / "src" / "stockfish"
        engine_pool = queue.Queue()
        for _ in range(n_jobs):
            engine = SimpleEngine.popen_uci(stockfish_path)
            engine.configure({"Threads": 1, "Hash": 32})
            engine_pool.put(engine)

        def process_position(fen_tokens):
            engine = engine_pool.get()
            try:
                fen = tokens_to_fen(fen_tokens.cpu())
                if not legal(fen):
                    return False, False, False
                engine.configure({"Clear Hash": None})
                is_counter_intuitive = counter_intuitive(fen, engine)
                puzzle = get_unique_puzzle_from_fen(fen, engine)
                is_unique = (puzzle is not None)
                return True, is_unique, (is_unique and is_counter_intuitive)
            except Exception:
                return False, False, False
            finally:
                engine_pool.put(engine)

        generated_count = 0
        local_legal = 0
        local_unique = 0
        local_counter_intuitive_unique = 0
        
        unwrapped_model = model.module if distributed else model
        batch_size = args.generation_batch_size
        
        while generated_count < local_n:
            b = min(batch_size, local_n - generated_count)
            
            if config.use_context:
                indices = torch.randint(0, len(testset), (b,)).tolist()
                sampled_items = [testset[idx] for idx in indices]
                themes_one_hot = torch.stack([torch.as_tensor(item[2]) for item in sampled_items]).to(device=device, dtype=torch.float32)
                scaled_ratings = torch.stack([torch.as_tensor(item[3]) for item in sampled_items]).to(device=device, dtype=torch.float32)
            else:
                themes_one_hot = None
                scaled_ratings = None
                
            with torch.no_grad():
                with torch.autocast(device_type=device_type, dtype=torch.bfloat16):
                    tokens = unwrapped_model.sample(themes_one_hot, scaled_ratings, batch_size=b, steps=256)
            
            if config.predict_moves:
                fen_tokens = tokens[:, :config.fen_length]
            else:
                fen_tokens = tokens
                
            batch_results = Parallel(n_jobs=n_jobs, backend="threading")(
                delayed(process_position)(fen_tokens[i]) for i in range(b)
            )
            
            for is_legal, is_unique, is_ci_unique in batch_results:
                if is_legal:
                    local_legal += 1
                if is_unique:
                    local_unique += 1
                if is_ci_unique:
                    local_counter_intuitive_unique += 1
                    
            generated_count += b

        while not engine_pool.empty():
            engine = engine_pool.get()
            engine.quit()

        counts = torch.tensor([local_n, local_legal, local_unique, local_counter_intuitive_unique], dtype=torch.float32, device=device)
        if distributed:
            all_reduce(counts, op=ReduceOp.SUM)
            
        if master_process:
            total_gen = counts[0].item()
            total_legal = counts[1].item()
            total_unique = counts[2].item()
            total_ci_unique = counts[3].item()
            
            legal_rate = total_legal / total_gen if total_gen > 0 else 0.0
            uniqueness_rate = total_unique / total_gen if total_gen > 0 else 0.0
            counter_intuitiveness_rate = total_ci_unique / total_unique if total_unique > 0 else 0.0
            puzzle_rate = total_ci_unique / total_gen if total_gen > 0 else 0.0
            
            validation_writer.add_scalar("Metrics/legal_rate", legal_rate, step)
            validation_writer.add_scalar("Metrics/uniqueness_rate", uniqueness_rate, step)
            validation_writer.add_scalar("Metrics/counter_intuitiveness_rate_given_unique", counter_intuitiveness_rate, step)
            validation_writer.add_scalar("Metrics/puzzle_rate", puzzle_rate, step)
            
        model.train()

    # ====================== TRAINING LOOP ======================
    step = 0
    epoch = 0
    if continue_from_checkpoint: step = checkpoint["step"]
    if continue_from_checkpoint: epoch = checkpoint["epoch"]

    if not continue_from_checkpoint and not args.skip_initial_eval: evaluate_puzzles(step)
    ended = False
    total = torch.zeros(3, dtype=torch.float32, device=device)
    while not ended:
        epoch += 1
        if distributed:
            trainsampler.set_epoch(epoch)

        for fen, move, theme, rating in trainloader:
            fen, move, theme, rating = fen.to(dtype=torch.long, device=device), move.to(dtype=torch.long, device=device), theme.to(dtype=torch.float32, device=device), rating.to(dtype=torch.float32, device=device)

            optimizer.zero_grad()

            # Gradient accumulation: split the batch into micro-batches to save GPU memory. Each micro-batch's
            # loss is summed and divided by the FULL batch size, so the gradient equals loss.mean() over the
            # full batch (same update as without accumulation).
            loss_parts = []
            for fen_mb, move_mb, theme_mb, rating_mb in zip(fen.chunk(args.grad_accum_steps), move.chunk(args.grad_accum_steps),
                                                            theme.chunk(args.grad_accum_steps), rating.chunk(args.grad_accum_steps)):
                if config.use_context:
                    loss_mb = compute_loss(model, fen_mb, move_mb, theme_mb, rating_mb)
                else:
                    loss_mb = compute_loss(model, fen_mb, move_mb, None, None)
                (loss_mb.sum() / len(fen)).backward()
                loss_parts.append(loss_mb.detach())
            loss = torch.cat(loss_parts)

            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            lr_scheduler.step()

            step += 1

            total[0] += loss.detach().sum()
            total[1] += len(fen) * norm.detach()
            total[2] += len(fen)
            if step % config.train_logging_interval == 0 or step == 1:
                if distributed: all_reduce(total, op=ReduceOp.SUM)
                if master_process: train_writer.add_scalar("Loss", total[0] / total[2], step)
                if master_process: train_writer.add_scalar("Grad norm", total[1] / total[2], step)
                total = torch.zeros(3, dtype=torch.float32, device=device)

            # validation
            if step % config.validation_interval == 0 or step == 1:
                model.eval()
                if distributed:
                    validationsampler.set_epoch(step // config.validation_interval)

                write_logits(step)
                write_fen(step)
                write_validation_loss(step)

                model.train()
            
            if args.n_evaluation_positions and step % args.evaluation_interval == 0:
                evaluate_puzzles(step)
            
            # create a checkpoint
            if step % config.save_interval == 0 or step >= config.n_steps:
                if master_process:
                    save_state()

            # are we finished?
            if step >= config.n_steps:
                ended = True
                break

    model.eval()
    validation_loss = compute_validation_loss()
    if master_process:
        train_writer.add_hparams({
            "masking_schedule": config.schedule,
            "n_heads": config.n_heads,
            "n_layers": config.n_layers,
            "embed_dim": config.embed_dim,
            "lr": config.lr,
            "weight_decay": config.weight_decay,
            "batch_size": config.batch_size,
            "n_steps": config.n_steps,
            "validation_interval": config.validation_interval,
            "train_logging_interval": config.train_logging_interval,
            "save_interval": config.save_interval,
            "n_validation_generations": config.n_validation_generations,
            "use_context": config.use_context,
            "elo_only": config.elo_only,
            "theme_only": config.theme_only,
            "cond_drop": config.cond_drop,
        }, {
            "validation_loss": validation_loss
        })

    if master_process: train_writer.close()
    if master_process: validation_writer.close()
    if distributed: destroy_process_group()


if __name__ == "__main__":
    main()
