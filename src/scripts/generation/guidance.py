"""Classifier guidance (CG) for the masked-diffusion puzzle generator.   NOT YET RUN WITH TORCH: run `python guidance.py`.

What it does
------------
At every denoising step we ask the position-only rating classifier (GlickFormer notebook) "what rating does the current
board have?" and nudge the diffusion logits of the still-masked board squares toward the target rating.

mode="masked" (default)  The classifier is fed the current board exactly as it was trained: unmasked squares are hard
    pieces, masked squares have channel 12 = 1, and t = fraction of masked squares. The gradient of the predicted rating
    with respect to the input says what changing a masked square into piece v would do, to first order:

        delta(i, v) = d pred / d x[i, channel(v)]  -  d pred / d x[i, 12]        (v = 0, "empty": just -d pred / d x[i, 12])

    (the second term is there because the mask channel switches off when the square gets a piece).
    The classifier's time input t (masked fraction) also drops by 1/64 whichever token is chosen, so that term is the
    same for all 13 tokens of a square, cancels in the softmax, and is left out.
mode="soft"  Alternative: feed the diffusion model's softmax as a soft board with the mask channel = 0 and t = 0. This
    input was never seen in training; kept only for comparison.

Strength: the direction comes from the gradient (normalised so its largest entry is 1), and the strength is
    scale * clip((target - pred) / sigma, -1, 1)
so the push is zero when the prediction is on target, grows with the error, saturates at |error| >= sigma, and flips sign
if the prediction overshoots. `scale` is therefore the largest possible logit shift in nats. Try 0.5, 1, 2, 4.

Hook (inside MaskedDiffusion.sample, right after the logits are computed, and after CFG if you use it):

    if guidance is not None:
        logits = guidance(logits, tokens, ratings)      # ratings = SCALED target ratings in [0, 1]

sample() is wrapped in @torch.compile and @torch.no_grad, so guided runs need an uncompiled copy of the sampling loop
(the hook itself uses torch.enable_grad()).

Caveats: the classifier sees only the board (no solution line, no move) and is weak; guidance is a first-order
approximation. Measure it with an independent evaluator (PuzzleNet + Stockfish line), and watch the legality rate.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint  # noqa: F401  (the notebook's model refers to torch.utils.checkpoint)

# ---- token ids, must match tokenization.FENTokens -------------------------------------------------------------------
N_PIECE_TOKENS = 13          # 0 = empty, 1..6 = white P N B R Q K, 7..12 = black p n b r q k
SIDE_WHITE, SIDE_BLACK = 13, 14
SIDE_INDEX = 64              # position of the side-to-move token in the FEN token sequence
MIN_RATING, MAX_RATING = 399, 3395   # tokenization.scale_ratings

# Rank flip s -> s ^ 56 (a1 <-> a8 ...). It maps FEN index <-> python-chess square, and it is its own inverse.
# White to move: canonical square of FEN index i is flip(i). Black to move (board mirrored): it is i itself.
_FLIP = torch.tensor([s ^ 56 for s in range(64)])


# ---- classifier: copied from glickformer_position_only_guidance_colab.ipynb --------------------------------------------
class Smolgen(nn.Module):
    def __init__(self, d_model, num_heads, shared_bias_projection):
        super().__init__(); self.h = num_heads; self.dc = max(1, d_model // 32); self.hs = d_model // 4
        self.compress = nn.Linear(d_model, self.dc, bias=False)
        self.hidden = nn.Linear(64 * self.dc, self.hs)
        self.generate = nn.Linear(self.hs, num_heads * self.hs)
        self.shared_bias_projection = shared_bias_projection
        self.norm_h = nn.LayerNorm(self.hs); self.norm_g = nn.LayerNorm(self.hs)

    def forward(self, x):
        b = x.size(0)
        h = self.norm_h(F.mish(self.hidden(self.compress(x).reshape(b, -1))))
        g = self.generate(h).reshape(b, self.h, self.hs)
        g = self.norm_g(F.mish(g))
        return self.shared_bias_projection(g).reshape(b, self.h, 64, 64)


class SmolgenAttention(nn.Module):
    def __init__(self, d_model, num_heads, shared_bias_projection):
        super().__init__(); assert d_model % num_heads == 0
        self.h = num_heads; self.dh = d_model // num_heads; self.scale = self.dh ** -0.5
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False); self.out = nn.Linear(d_model, d_model)
        self.smolgen = Smolgen(d_model, num_heads, shared_bias_projection)

    def forward(self, x):
        b, s, d = x.shape
        qkv = self.qkv(x).reshape(b, s, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + self.smolgen(x)
        a = scores.softmax(-1)
        return self.out(torch.matmul(a, v).transpose(1, 2).reshape(b, s, d))


class ChessFormerBlock(nn.Module):
    def __init__(self, d_model, num_heads, shared_bias_projection):
        super().__init__(); self.n1 = nn.LayerNorm(d_model); self.n2 = nn.LayerNorm(d_model)
        self.attn = SmolgenAttention(d_model, num_heads, shared_bias_projection)
        self.ff = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.Mish(), nn.Linear(4 * d_model, d_model))

    def forward(self, x):
        x = x + self.attn(self.n1(x)); return x + self.ff(self.n2(x))


class PositionGlickFormer(nn.Module):
    def __init__(self, d_model, num_layers, num_heads, dz, de, num_classes, checkpoint_blocks=True):
        super().__init__(); self.checkpoint_blocks = checkpoint_blocks
        self.input_projection = nn.Linear(16, d_model)
        self.square_embedding = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)
        self.time_mlp = nn.Sequential(nn.Linear(1, d_model), nn.Mish(), nn.Linear(d_model, d_model))
        hs = d_model // 4
        self.shared_bias_projection = nn.Linear(hs, 64 * 64, bias=False)
        self.blocks = nn.ModuleList([ChessFormerBlock(d_model, num_heads, self.shared_bias_projection)
                                     for _ in range(num_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.token_compress = nn.Linear(d_model, dz)
        self.board_project = nn.Linear(64 * dz, de)
        self.rating_head = nn.Sequential(nn.Mish(), nn.Linear(de, de // 2), nn.Mish(), nn.Linear(de // 2, 1))
        self.class_head = nn.Sequential(nn.Mish(), nn.Linear(de, num_classes))

    def forward(self, x, t):
        h = self.input_projection(x) + self.square_embedding + self.time_mlp(t[:, None])[:, None, :]
        for block in self.blocks:
            if self.training and self.checkpoint_blocks:
                h = torch.utils.checkpoint.checkpoint(block, h, use_reentrant=False)
            else:
                h = block(h)
        h = self.final_norm(h)
        board = self.board_project(self.token_compress(h).reshape(h.size(0), -1))
        return self.rating_head(board).squeeze(-1), self.class_head(board)


def load_rating_classifier(path, device):
    """Returns (frozen classifier, rating_mean, rating_std) from the notebook's best_*.pt checkpoint."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    c = ckpt["config"]
    net = PositionGlickFormer(c["d_model"], c["layers"], c["heads"], c["dz"], c["de"],
                              len(ckpt["boundaries"]) + 1, checkpoint_blocks=False)
    net.load_state_dict(ckpt["model"])
    net.to(device).eval().requires_grad_(False)
    return net, float(ckpt["rating_mean"]), float(ckpt["rating_std"])


# ---- board encoding (same layout as the notebook's PuzzleShard) ------------------------------------------------------
def encode_board(board_probs, p_white, mask=None):
    """board_probs: (B, 64, 13) piece probabilities in FEN order (all zero on masked squares in "masked" mode).
    p_white: (B,) P(white to move) (0 or 1 for a hard side). mask: (B, 64) 1 where masked, FEN order, or None.
    Returns (B, 64, 16): channels 0-5 mover pieces, 6-11 opponent pieces, 12 = masked, 13-15 reserved (0)."""
    flip = _FLIP.to(board_probs.device)
    if mask is None:
        mask = board_probs.new_zeros(board_probs.shape[:2])
    ext = torch.cat([board_probs, mask[..., None]], dim=-1)              # (B, 64, 14): 13 pieces + mask
    pad = ext.new_zeros(ext.size(0), 64, 3)
    w, b = ext[:, flip], ext                                             # white: flipped order; black: FEN order
    white = torch.cat([w[..., 1:7], w[..., 7:13], w[..., 13:14], pad], dim=-1)
    black = torch.cat([b[..., 7:13], b[..., 1:7], b[..., 13:14], pad], dim=-1)
    pw = p_white[:, None, None]
    return pw * white + (1.0 - pw) * black


def gradient_to_tokens(gx, white):
    """d pred / d x (B, 64, 16, canonical order) -> first-order change of pred if each FEN square became each piece
    token: (B, 64, 13). Token 0 (empty) switches only the mask channel off."""
    flip = _FLIP.to(gx.device)

    def per_side(gfen, is_white):
        g = gfen.new_zeros(gfen.size(0), 64, N_PIECE_TOKENS)
        if is_white:
            g[..., 1:13] = gfen[..., 0:12]
        else:                                    # mover = black: white pieces are the opponent's (channels 6-11)
            g[..., 1:7] = gfen[..., 6:12]
            g[..., 7:13] = gfen[..., 0:6]
        return g - gfen[..., 12:13]

    return torch.where(white[:, None, None], per_side(gx[:, flip], True), per_side(gx, False))


class RatingClassifierGuidance:
    def __init__(self, classifier, rating_mean, rating_std, mask_token, scale=1.0, sigma=250.0,
                 max_masked_frac=0.9, mode="masked"):
        assert mode in ("masked", "soft")
        self.classifier, self.rating_mean, self.rating_std = classifier, rating_mean, rating_std
        self.mask_token, self.scale, self.sigma = mask_token, scale, sigma
        self.max_masked_frac, self.mode = max_masked_frac, mode
        self.last_pred = None           # classifier's predicted rating of the current board (for logging)

    def _token_gradients(self, logits, tokens):
        """Returns (g (B,64,13), pred (B,) in rating points). Needs grad mode."""
        board = tokens[:, :64]
        masked = board == self.mask_token
        frac = masked.float().mean(dim=1)
        side_tok = tokens[:, SIDE_INDEX]
        side_logits = logits[:, SIDE_INDEX, SIDE_WHITE:SIDE_BLACK + 1].detach().float()
        white = torch.where(side_tok != self.mask_token, side_tok == SIDE_WHITE,      # hard side; argmax if still masked
                            side_logits[:, 0] >= side_logits[:, 1])
        known = torch.where(masked | (board >= N_PIECE_TOKENS), torch.zeros_like(board), board)  # junk tokens = empty
        hard = F.one_hot(known, N_PIECE_TOKENS).float() * (~masked)[..., None].float()           # masked -> zeros

        if self.mode == "masked":
            x = encode_board(hard, white.float(), masked.float()).requires_grad_(True)
            pred_norm, _ = self.classifier(x, frac)
            pred = pred_norm.float() * self.rating_std + self.rating_mean
            (gx,) = torch.autograd.grad(pred.sum(), x)
            return gradient_to_tokens(gx, white), pred.detach()

        soft = F.softmax(logits[:, :64, :N_PIECE_TOKENS].detach().float(), dim=-1)
        probs = torch.where(masked[..., None], soft, hard).requires_grad_(True)
        x = encode_board(probs, white.float())
        pred_norm, _ = self.classifier(x, torch.zeros_like(frac))
        pred = pred_norm.float() * self.rating_std + self.rating_mean
        (g,) = torch.autograd.grad(pred.sum(), probs)
        return g, pred.detach()

    def __call__(self, logits, tokens, target_scaled):
        if self.mask_token != logits.size(-1):
            raise ValueError(f"mask_token={self.mask_token} but the model has {logits.size(-1)} output tokens: pass "
                             "config.mask_token (Config sets it to n_tokens), otherwise no square counts as masked")
        masked = tokens[:, :64] == self.mask_token
        active = masked.float().mean(dim=1) <= self.max_masked_frac     # skip while the board is mostly masked
        if self.scale == 0 or not bool(active.any()):
            return logits

        target = target_scaled.float() * (MAX_RATING - MIN_RATING) + MIN_RATING
        with torch.enable_grad(), torch.autocast(device_type=logits.device.type, enabled=False):   # fp32 classifier
            g, pred = self._token_gradients(logits, tokens)
        self.last_pred = pred

        g = g * masked[..., None]                                        # only masked squares can still change
        direction = g / (g.abs().amax(dim=(1, 2), keepdim=True) + 1e-8)  # largest entry = 1
        strength = self.scale * ((target - pred) / self.sigma).clamp(-1.0, 1.0) * active.float()
        out = logits.clone()
        out[:, :64, :N_PIECE_TOKENS] += (direction * strength[:, None, None]).to(out.dtype)
        return out


# ---- self-test: run once on the instance ---------------------------------------------------------------------------
class _LinearFake(nn.Module):
    """pred = sum(w * x): its gradient is exactly w, so the first-order change is exact."""
    def __init__(self):
        super().__init__(); self.w = nn.Parameter(torch.randn(64, 16), requires_grad=False)

    def forward(self, x, t):
        return (x * self.w).sum(dim=(1, 2)), None


def self_test(device="cpu"):
    torch.manual_seed(0)
    results = []                       # every check must pass
    B, L, V, MASK = 4, 81, 52, 52

    # 1) encode_board must reproduce the notebook's encoding for real positions, including masked squares (needs python-chess)
    try:
        import chess
        ok = True
        for fen in ["rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
                    "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4"]:
            board = chess.Board(fen)
            mover_white = board.turn == chess.WHITE
            toks = torch.zeros(64, dtype=torch.long)
            for idx in range(64):
                piece = board.piece_at(chess.square(idx % 8, 7 - idx // 8))
                if piece:
                    toks[idx] = piece.piece_type + (0 if piece.color == chess.WHITE else 6)
            masked = torch.rand(64) < 0.4
            ref = torch.zeros(64, 16)                                   # the notebook's PuzzleShard logic
            for idx in range(64):
                square = chess.square(idx % 8, 7 - idx // 8)
                canonical = square if mover_white else chess.square_mirror(square)
                if masked[idx]:
                    ref[canonical, 12] = 1.0
                    continue
                piece = board.piece_at(square)
                if piece:
                    ch = (piece.piece_type - 1) + (0 if (piece.color == chess.WHITE) == mover_white else 6)
                    ref[canonical, ch] = 1.0
            hard = F.one_hot(toks, N_PIECE_TOKENS).float() * (~masked)[:, None].float()
            mine = encode_board(hard[None], torch.tensor([float(mover_white)]), masked.float()[None])[0]
            ok &= torch.allclose(ref, mine)
        print("encoding matches the notebook (python-chess, with masked squares):", ok)
        results.append(bool(ok))
    except ImportError:
        print("python-chess not installed: skipped the encoding check")

    # 2) first-order gradient mapping is exact for a linear classifier (both sides to move)
    ok = True
    for white_to_move in (True, False):
        net = _LinearFake().to(device)
        g = RatingClassifierGuidance(net, 0.0, 1.0, MASK)
        tokens = torch.randint(0, 13, (2, L), device=device)
        tokens[:, SIDE_INDEX] = SIDE_WHITE if white_to_move else SIDE_BLACK
        tokens[:, :64][torch.rand(2, 64, device=device) < 0.5] = MASK
        logits = torch.randn(2, L, V, device=device)
        with torch.enable_grad():
            got, _ = g._token_gradients(logits, tokens)

        def pred_of(tk):
            masked = tk[:, :64] == MASK
            hard = F.one_hot(torch.where(masked, torch.zeros_like(tk[:, :64]), tk[:, :64]), 13).float() \
                * (~masked)[..., None].float()
            x = encode_board(hard, torch.full((tk.size(0),), float(white_to_move), device=device), masked.float())
            return net(x, None)[0]
        base = pred_of(tokens)
        for b in range(2):
            for i in torch.nonzero(tokens[b, :64] == MASK).flatten().tolist()[:5]:
                for v in range(13):
                    t2 = tokens.clone(); t2[b, i] = v
                    ok &= bool(torch.isclose(pred_of(t2)[b] - base[b], got[b, i, v], atol=1e-4))
    print("gradient -> token mapping equals the exact change (linear classifier):", ok)
    results.append(bool(ok))

    # 3) strength: zero on target, proportional to the error, saturating, and sign flips when the error flips
    net = PositionGlickFormer(64, 2, 4, 8, 32, 9, checkpoint_blocks=False).to(device).eval().requires_grad_(False)
    g = RatingClassifierGuidance(net, 1516.0, 543.0, MASK, scale=2.0, sigma=250.0, max_masked_frac=1.0)
    tokens = torch.randint(0, 13, (B, L), device=device)
    tokens[:, SIDE_INDEX] = SIDE_WHITE
    tokens[:, :64][torch.rand(B, 64, device=device) < 0.5] = MASK
    logits = torch.randn(B, L, V, device=device)

    def scaled(r):
        return (r - MIN_RATING) / (MAX_RATING - MIN_RATING)
    g(logits, tokens, torch.full((B,), 0.5, device=device))
    pred = g.last_pred.clone()
    for (name, delta), expect in zip((("target = prediction", 0.0), ("target = prediction - 125", -125.0),
                                      ("target = prediction + 125", 125.0), ("target = prediction + 1000", 1000.0)),
                                     (0.0, 1.0, 1.0, 2.0)):
        out = g(logits, tokens, scaled(pred + delta))
        shift = float((out - logits).abs().max())
        print(f"max shift, {name:26s}: {shift:.3f}   (expect {expect})")
        results.append(abs(shift - expect) < 1e-2)
    out_up, out_down = g(logits, tokens, scaled(pred + 500.0)), g(logits, tokens, scaled(pred - 500.0))
    reverses = bool(torch.allclose(out_up - logits, -(out_down - logits), atol=1e-5))
    print("push reverses with the sign of the error:", reverses)
    results.append(reverses)
    shifted = (g(logits, tokens, scaled(pred + 500.0)) - logits).abs()
    masked = tokens[:, :64] == MASK
    outside = (float(shifted[:, :64, :13][~masked].max()), float(shifted[:, :64, 13:].max()), float(shifted[:, 64:].max()))
    print("changed outside masked board squares / piece tokens:", outside, "(expect all 0)")
    results.append(max(outside) == 0.0)
    print("SELF-TEST", "PASSED" if all(results) else "FAILED")
    if not all(results):
        raise SystemExit(1)


def smoke_test_checkpoint(path, device="cpu"):
    """Load the real notebook checkpoint: it must load, predict plausible ratings and give finite gradients."""
    net, mean, std = load_rating_classifier(path, device)
    g = RatingClassifierGuidance(net, mean, std, mask_token=52)       # stand-in id for this check: any id >= 13 works
    glyph = {c: i for i, c in enumerate(".PNBRQKpnbrqk")}
    board = torch.tensor([glyph[c] for c in "rnbqkbnr" + "p" * 8 + "." * 32 + "P" * 8 + "RNBQKBNR"], device=device)
    ok = True
    for frac in (0.0, 0.3, 0.6, 0.9):
        tokens = torch.zeros(1, 81, dtype=torch.long, device=device)
        tokens[0, :64] = board
        tokens[0, SIDE_INDEX] = SIDE_WHITE
        tokens[0, :64][torch.rand(64, device=device) < frac] = 52
        with torch.enable_grad():
            gtok, pred = g._token_gradients(torch.randn(1, 81, 52, device=device), tokens)
        finite = bool(torch.isfinite(gtok).all() and torch.isfinite(pred).all())
        ok &= finite
        print(f"checkpoint, start position ~{frac:.0%} masked: predicted rating {float(pred):7.1f}, finite: {finite}")
    print("CHECKPOINT SMOKE TEST", "PASSED" if ok else "FAILED")
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None, help="also smoke-test the real classifier checkpoint")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    self_test(dev)
    if a.checkpoint:
        smoke_test_checkpoint(a.checkpoint, dev)
