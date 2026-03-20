"""
The `train_gpt.py` and `train_gpt_mlx.py` scripts are intended as good launching-off points for new participants, not SOTA configs. We'll accept PRs that tune, improve, or simplify these scripts without significantly increasing complexity, but competitive submissions should stay in the `/records` folder.

Hard stop: To keep readable for newcomers, let's make sure `train_gpt.py` and `train_gpt_mlx.py` never are longer than 1500 lines.
"""

from __future__ import annotations

import copy
import glob
import inspect
import io
import math
import os
import random
import subprocess
import sys
import time
import uuid
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.parallel import DistributedDataParallel as DDP
from training_diagnostics import (
    OnlineDiagnostics,
    build_frequency_bucket_lut,
    collect_gradient_metrics,
    emit_diag_json,
    eval_validation_diagnostics,
)

# -----------------------------
# HYPERPARAMETERS
# -----------------------------
# Default Simple Baseline run:
# - 9 transformer blocks at width 512
# - 8 attention heads with 4 KV heads (GQA) and 2x MLP expansion
# - vocab size 1024, sequence length 1024, tied embeddings
# - 524,288 train tokens per step for 20,000 iterations with a ~10 minute cap

class Hyperparameters:
    # Data paths are shard globs produced by the existing preprocessing pipeline.
    data_path = os.environ.get("DATA_PATH", "./data/datasets/fineweb10B_sp1024")
    train_files = os.path.join(data_path, "fineweb_train_*.bin")
    val_files = os.path.join(data_path, "fineweb_val_*.bin")
    tokenizer_path = os.environ.get("TOKENIZER_PATH", "./data/tokenizers/fineweb_1024_bpe.model")
    run_id = os.environ.get("RUN_ID", str(uuid.uuid4()))
    seed = int(os.environ.get("SEED", 1337))

    # Validation cadence and batch size. Validation always uses the full fineweb_val split.
    val_batch_size = int(os.environ.get("VAL_BATCH_SIZE", 524_288))
    val_loss_every = int(os.environ.get("VAL_LOSS_EVERY", 1000))
    train_log_every = int(os.environ.get("TRAIN_LOG_EVERY", 200))
    diag_eval_tokens = int(os.environ.get("DIAG_EVAL_TOKENS", 1_048_576))
    diag_eval_batch_seqs = int(os.environ.get("DIAG_EVAL_BATCH_SEQS", 16))
    diag_heavy_every = int(os.environ.get("DIAG_HEAVY_EVERY", 200))
    doc_eval_stride = int(os.environ.get("DOC_EVAL_STRIDE", 128))
    doc_eval_seq_len = int(os.environ.get("DOC_EVAL_SEQ_LEN", os.environ.get("TRAIN_SEQ_LEN", "1024")))

    # Training length.
    iterations = int(os.environ.get("ITERATIONS", 20000))
    warmdown_iters = int(os.environ.get("WARMDOWN_ITERS", 1200))
    warmup_steps = int(os.environ.get("WARMUP_STEPS", 20))
    train_batch_tokens = int(os.environ.get("TRAIN_BATCH_TOKENS", 524_288))
    train_seq_len = int(os.environ.get("TRAIN_SEQ_LEN", 1024))
    max_wallclock_seconds = float(os.environ.get("MAX_WALLCLOCK_SECONDS", 600.0))
    qk_gain_init = float(os.environ.get("QK_GAIN_INIT", 1.5))

    # Model shape.
    vocab_size = int(os.environ.get("VOCAB_SIZE", 1024))
    num_layers = int(os.environ.get("NUM_LAYERS", 9))
    num_kv_heads = int(os.environ.get("NUM_KV_HEADS", 4))
    model_dim = int(os.environ.get("MODEL_DIM", 512))
    num_heads = int(os.environ.get("NUM_HEADS", 8))
    mlp_mult = int(os.environ.get("MLP_MULT", 2))
    tie_embeddings = bool(int(os.environ.get("TIE_EMBEDDINGS", "1")))
    rope_base = float(os.environ.get("ROPE_BASE", 10000.0))
    logit_softcap = float(os.environ.get("LOGIT_SOFTCAP", 30.0))

    # Optimizer hyperparameters.
    embed_lr = float(os.environ.get("EMBED_LR", 0.6))
    head_lr = float(os.environ.get("HEAD_LR", 0.008))
    tied_embed_lr = float(os.environ.get("TIED_EMBED_LR", 0.05))
    tied_embed_init_std = float(os.environ.get("TIED_EMBED_INIT_STD", 0.005))
    matrix_lr = float(os.environ.get("MATRIX_LR", 0.04))
    scalar_lr = float(os.environ.get("SCALAR_LR", 0.04))
    muon_momentum = float(os.environ.get("MUON_MOMENTUM", 0.95))
    muon_backend_steps = int(os.environ.get("MUON_BACKEND_STEPS", 5))
    muon_momentum_warmup_start = float(os.environ.get("MUON_MOMENTUM_WARMUP_START", 0.85))
    muon_momentum_warmup_steps = int(os.environ.get("MUON_MOMENTUM_WARMUP_STEPS", 500))
    beta1 = float(os.environ.get("BETA1", 0.9))
    beta2 = float(os.environ.get("BETA2", 0.95))
    adam_eps = float(os.environ.get("ADAM_EPS", 1e-8))
    grad_clip_norm = float(os.environ.get("GRAD_CLIP_NORM", 0.0))
    ttt_lora_rank = int(os.environ.get("TTT_LORA_RANK", 8))
    ttt_lora_alpha = float(os.environ.get("TTT_LORA_ALPHA", 16.0))
    ttt_lora_lr = float(os.environ.get("TTT_LORA_LR", 0.02))
    ttt_lora_layers = int(os.environ.get("TTT_LORA_LAYERS", 4))
    ttt_steps_per_stride = int(os.environ.get("TTT_STEPS_PER_STRIDE", 1))
    ttt_adapt_tokens = int(os.environ.get("TTT_ADAPT_TOKENS", os.environ.get("DOC_EVAL_STRIDE", "128")))
    ttt_state_momentum = float(os.environ.get("TTT_STATE_MOMENTUM", 0.8))
    prefill_len = int(os.environ.get("PREFILL_LEN", os.environ.get("DOC_EVAL_SEQ_LEN", os.environ.get("TRAIN_SEQ_LEN", "1024"))))
    score_block = int(os.environ.get("SCORE_BLOCK", os.environ.get("DOC_EVAL_STRIDE", "128")))
    kv_dtype = os.environ.get("KV_DTYPE", "bfloat16")
    max_eval_seq_len = int(os.environ.get("MAX_EVAL_SEQ_LEN", os.environ.get("DOC_EVAL_SEQ_LEN", os.environ.get("TRAIN_SEQ_LEN", "1024"))))

# -----------------------------
# MUON OPTIMIZER 
# -----------------------------
# 
# As borrowed from modded-nanogpt
# Background on Muon: https://kellerjordan.github.io/posts/muon/

def zeropower_via_newtonschulz5(G: Tensor, steps: int = 10, eps: float = 1e-7) -> Tensor:
    # Orthogonalize a 2D update matrix with a fast Newton-Schulz iteration.
    # Muon uses this to normalize matrix-shaped gradients before applying them.
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    X /= X.norm() + eps
    transposed = G.size(0) > G.size(1)
    if transposed:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    return X.T if transposed else X


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr: float, momentum: float, backend_steps: int, nesterov: bool = True):
        super().__init__(
            params,
            dict(lr=lr, momentum=momentum, backend_steps=backend_steps, nesterov=nesterov),
        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        distributed = dist.is_available() and dist.is_initialized()
        world_size = dist.get_world_size() if distributed else 1
        rank = dist.get_rank() if distributed else 0

        for group in self.param_groups:
            params = group["params"]
            if not params:
                continue
            lr = group["lr"]
            momentum = group["momentum"]
            backend_steps = group["backend_steps"]
            nesterov = group["nesterov"]

            total_params = sum(int(p.numel()) for p in params)
            updates_flat = torch.zeros(total_params, device=params[0].device, dtype=torch.bfloat16)

            curr = 0
            for i, p in enumerate(params):
                if i % world_size == rank and p.grad is not None:
                    g = p.grad
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(g)
                    buf = state["momentum_buffer"]
                    buf.mul_(momentum).add_(g)
                    if nesterov:
                        g = g.add(buf, alpha=momentum)
                    g = zeropower_via_newtonschulz5(g, steps=backend_steps)
                    # Scale correction from Muon reference implementations.
                    g *= max(1, g.size(0) / g.size(1)) ** 0.5
                    updates_flat[curr : curr + p.numel()] = g.reshape(-1)
                curr += p.numel()

            if distributed:
                dist.all_reduce(updates_flat, op=dist.ReduceOp.SUM)

            curr = 0
            for p in params:
                g = updates_flat[curr : curr + p.numel()].view_as(p).to(dtype=p.dtype)
                p.add_(g, alpha=-lr)
                curr += p.numel()

        return loss


# -----------------------------
# TOKENIZER-AGNOSTIC EVALUATION SETUP 
# -----------------------------
#
# It's common for small models have a large fraction of their parameters be embeddings, since the 2 * d_model * d_vocab vectors can be gigantic.
# Instead of locking the tokenizer, we let you bring your own and calculate our validation metrics on the average compression of the validation set.
# We calculate BPB (bits-per-byte) instead of validation loss, so we need methods to count the number of bits per token in the tokenizer.
# Note: Submissions that edit the tokenizer will be examined more carefully, since screwing this up might unjustly improve your score.

def build_sentencepiece_luts(
    sp: spm.SentencePieceProcessor, vocab_size: int, device: torch.device
) -> tuple[Tensor, Tensor, Tensor]:
    sp_vocab_size = int(sp.vocab_size())
    table_size = max(sp_vocab_size, vocab_size)
    base_bytes_np = np.zeros((table_size,), dtype=np.int16)
    has_leading_space_np = np.zeros((table_size,), dtype=np.bool_)
    is_boundary_token_np = np.ones((table_size,), dtype=np.bool_)
    for token_id in range(sp_vocab_size):
        if sp.is_control(token_id) or sp.is_unknown(token_id) or sp.is_unused(token_id):
            continue
        is_boundary_token_np[token_id] = False
        if sp.is_byte(token_id):
            base_bytes_np[token_id] = 1
            continue
        piece = sp.id_to_piece(token_id)
        if piece.startswith("▁"):
            has_leading_space_np[token_id] = True
            piece = piece[1:]
        base_bytes_np[token_id] = len(piece.encode("utf-8"))
    return (
        torch.tensor(base_bytes_np, dtype=torch.int16, device=device),
        torch.tensor(has_leading_space_np, dtype=torch.bool, device=device),
        torch.tensor(is_boundary_token_np, dtype=torch.bool, device=device),
    )


def load_token_stream(pattern: str) -> Tensor:
    files = [Path(p) for p in sorted(glob.glob(pattern))]
    if not files:
        raise FileNotFoundError(f"No files found for pattern: {pattern}")
    return torch.cat([load_data_shard(file) for file in files]).contiguous()


def eval_val(
    args: Hyperparameters,
    model: nn.Module,
    rank: int,
    world_size: int,
    device: torch.device,
    grad_accum_steps: int,
    val_tokens: Tensor,
    base_bytes_lut: Tensor,
    has_leading_space_lut: Tensor,
    is_boundary_token_lut: Tensor,
) -> tuple[float, float]:
    # Validation computes two metrics:
    # - val_loss: token cross-entropy (natural log)
    # - val_bpb: tokenizer-agnostic compression metric used by the challenge
    local_batch_tokens = args.val_batch_size // (world_size * grad_accum_steps)
    if local_batch_tokens < args.train_seq_len:
        raise ValueError(
            "VAL_BATCH_SIZE must provide at least one sequence per rank; "
            f"got VAL_BATCH_SIZE={args.val_batch_size}, WORLD_SIZE={world_size}, "
            f"GRAD_ACCUM_STEPS={grad_accum_steps}, TRAIN_SEQ_LEN={args.train_seq_len}"
        )
    local_batch_seqs = local_batch_tokens // args.train_seq_len
    total_seqs = (val_tokens.numel() - 1) // args.train_seq_len
    seq_start = (total_seqs * rank) // world_size
    seq_end = (total_seqs * (rank + 1)) // world_size
    val_loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    val_token_count = torch.zeros((), device=device, dtype=torch.float64)
    val_byte_count = torch.zeros((), device=device, dtype=torch.float64)

    model.eval()
    with torch.inference_mode():
        for batch_seq_start in range(seq_start, seq_end, local_batch_seqs):
            batch_seq_end = min(batch_seq_start + local_batch_seqs, seq_end)
            raw_start = batch_seq_start * args.train_seq_len
            raw_end = batch_seq_end * args.train_seq_len + 1
            local = val_tokens[raw_start:raw_end].to(device=device, dtype=torch.int64, non_blocking=True)
            x = local[:-1].reshape(-1, args.train_seq_len)
            y = local[1:].reshape(-1, args.train_seq_len)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                batch_loss = model(x, y).detach()
            batch_token_count = float(y.numel())
            val_loss_sum += batch_loss.to(torch.float64) * batch_token_count
            val_token_count += batch_token_count
            prev_ids = x.reshape(-1)
            tgt_ids = y.reshape(-1)
            token_bytes = base_bytes_lut[tgt_ids].to(dtype=torch.int16)
            token_bytes += (has_leading_space_lut[tgt_ids] & ~is_boundary_token_lut[prev_ids]).to(dtype=torch.int16)
            val_byte_count += token_bytes.to(torch.float64).sum()

    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(val_loss_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(val_token_count, op=dist.ReduceOp.SUM)
        dist.all_reduce(val_byte_count, op=dist.ReduceOp.SUM)

    val_loss = val_loss_sum / val_token_count
    bits_per_token = val_loss.item() / math.log(2.0)
    tokens_per_byte = val_token_count.item() / val_byte_count.item()
    model.train()
    return float(val_loss.item()), float(bits_per_token * tokens_per_byte)


BOS_ID = 1


def find_document_spans(tokens: Tensor, bos_id: int = BOS_ID) -> list[tuple[int, int]]:
    if tokens.numel() < 2:
        return []
    bos_positions = (tokens == bos_id).nonzero(as_tuple=True)[0].tolist()
    if not bos_positions:
        return [(0, int(tokens.numel()))]
    if bos_positions[0] != 0:
        bos_positions = [0] + bos_positions
    spans: list[tuple[int, int]] = []
    for i, start in enumerate(bos_positions):
        stop = bos_positions[i + 1] if i + 1 < len(bos_positions) else int(tokens.numel())
        if stop - start >= 2:
            spans.append((start, stop))
    return spans


def take_rank_slice(items: list[tuple[int, int]], rank: int, world_size: int) -> list[tuple[int, int]]:
    lo = len(items) * rank // world_size
    hi = len(items) * (rank + 1) // world_size
    return items[lo:hi]


@dataclass(frozen=True)
class DocumentWindow:
    window_start: int
    window_stop: int
    score_start: int
    score_stop: int
    adapt_start: int
    adapt_stop: int


def iter_document_windows(num_tokens: int, max_seq_len: int, stride: int, adapt_tokens: int):
    pred_tokens = num_tokens - 1
    if pred_tokens <= 0:
        return
    max_seq_len = max(1, max_seq_len)
    step = max(1, stride)
    adapt_tokens = max(1, adapt_tokens)
    for score_start in range(0, pred_tokens, step):
        score_stop = min(score_start + step, pred_tokens)
        window_stop = score_stop
        window_start = max(0, window_stop - max_seq_len)
        score_lo = score_start - window_start
        score_hi = score_stop - window_start
        adapt_width = min(adapt_tokens, score_hi - score_lo)
        adapt_lo = score_hi - adapt_width
        yield DocumentWindow(
            window_start=window_start,
            window_stop=window_stop,
            score_start=score_lo,
            score_stop=score_hi,
            adapt_start=adapt_lo,
            adapt_stop=score_hi,
        )


def token_nll(logits: Tensor, targets: Tensor) -> Tensor:
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)).float(),
        targets.reshape(-1),
        reduction="none",
    ).reshape_as(targets)


def accumulate_scored_span(
    losses: Tensor,
    x: Tensor,
    y: Tensor,
    score_lo: int,
    score_hi: int,
    base_bytes_lut: Tensor,
    has_leading_space_lut: Tensor,
    is_boundary_token_lut: Tensor,
    loss_sum: Tensor,
    byte_sum: Tensor,
    token_count: Tensor,
) -> None:
    scored_losses = losses[score_lo:score_hi].to(torch.float64)
    prev = x[score_lo:score_hi]
    tgt = y[score_lo:score_hi]
    token_bytes = base_bytes_lut[tgt].to(torch.float64)
    token_bytes += (has_leading_space_lut[tgt] & ~is_boundary_token_lut[prev]).to(torch.float64)
    loss_sum += scored_losses.sum()
    byte_sum += token_bytes.sum()
    token_count += float(score_hi - score_lo)


def weighted_ttt_loss(losses: Tensor, start: int, stop: int) -> Tensor:
    span = losses[start:stop]
    if span.numel() <= 1:
        return span.mean()
    weights = torch.linspace(0.5, 1.0, span.numel(), device=span.device, dtype=span.dtype)
    weights /= weights.sum()
    return torch.sum(span * weights)


def reduce_validation_totals(loss_sum: Tensor, token_count: Tensor, byte_count: Tensor) -> tuple[float, float]:
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(loss_sum, op=dist.ReduceOp.SUM)
        dist.all_reduce(token_count, op=dist.ReduceOp.SUM)
        dist.all_reduce(byte_count, op=dist.ReduceOp.SUM)
    val_loss = float((loss_sum / token_count).item())
    bits_per_token = val_loss / math.log(2.0)
    tokens_per_byte = token_count.item() / byte_count.item()
    return val_loss, float(bits_per_token * tokens_per_byte)


def resolve_kv_cache_dtype(name: str) -> torch.dtype:
    key = name.strip().lower()
    mapping = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "half": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if key not in mapping:
        supported = ", ".join(sorted(mapping))
        raise ValueError(f"Unsupported KV_DTYPE={name!r}; expected one of: {supported}")
    return mapping[key]

# -----------------------------
# POST-TRAINING QUANTIZATION
# -----------------------------
#
# It's silly to export our model, which is trained in bf16 and fp32, at that same precision.
# Instead, we get approximately the same model (with a small hit) by quantizing the model to int8 & zlib compressing.
# We can then decompress the model and run in higher precision for evaluation, after closing in under the size limit.

CONTROL_TENSOR_NAME_PATTERNS = tuple(
    pattern
    for pattern in os.environ.get(
        "CONTROL_TENSOR_NAME_PATTERNS",
        "attn_scale,attn_scales,mlp_scale,mlp_scales,resid_mix,resid_mixes,q_gain,skip_weight,skip_weights",
    ).split(",")
    if pattern
)
INT8_KEEP_FLOAT_FP32_NAME_PATTERNS = tuple(
    pattern
    for pattern in os.environ.get(
        "INT8_KEEP_FLOAT_FP32_NAME_PATTERNS",
        ",".join(CONTROL_TENSOR_NAME_PATTERNS),
    ).split(",")
    if pattern
)
INT8_KEEP_FLOAT_MAX_NUMEL = 65_536
INT8_KEEP_FLOAT_STORE_DTYPE = torch.float16
INT8_PER_ROW_SCALE_DTYPE = torch.float16
INT8_CLIP_PERCENTILE = 99.99984
INT8_CLIP_Q = INT8_CLIP_PERCENTILE / 100.0

def tensor_nbytes(t: Tensor) -> int:
    return int(t.numel()) * int(t.element_size())

def keep_float_tensor(name: str, t: Tensor, passthrough_orig_dtypes: dict[str, str]) -> Tensor:
    if any(pattern in name for pattern in INT8_KEEP_FLOAT_FP32_NAME_PATTERNS):
        return t.float().contiguous()
    if t.dtype in {torch.float32, torch.bfloat16}:
        passthrough_orig_dtypes[name] = str(t.dtype).removeprefix("torch.")
        return t.to(dtype=INT8_KEEP_FLOAT_STORE_DTYPE).contiguous()
    return t

def quantize_float_tensor(t: Tensor) -> tuple[Tensor, Tensor]:
    t32 = t.float()
    if t32.ndim == 2:
        # Matrices get one scale per row, which usually tracks output-channel
        # ranges much better than a single tensor-wide scale.
        clip_abs = (
            torch.quantile(t32.abs(), INT8_CLIP_Q, dim=1)
            if t32.numel()
            else torch.empty((t32.shape[0],), dtype=torch.float32)
        )
        clipped = torch.maximum(torch.minimum(t32, clip_abs[:, None]), -clip_abs[:, None])
        scale = (clip_abs / 127.0).clamp_min(1.0 / 127.0)
        q = torch.clamp(torch.round(clipped / scale[:, None]), -127, 127).to(torch.int8).contiguous()
        return q, scale.to(dtype=INT8_PER_ROW_SCALE_DTYPE).contiguous()

    # Vectors / scalars use a simpler per-tensor scale.
    clip_abs = float(torch.quantile(t32.abs().flatten(), INT8_CLIP_Q).item()) if t32.numel() else 0.0
    scale = torch.tensor(clip_abs / 127.0 if clip_abs > 0 else 1.0, dtype=torch.float32)
    q = torch.clamp(torch.round(torch.clamp(t32, -clip_abs, clip_abs) / scale), -127, 127).to(torch.int8).contiguous()
    return q, scale

def quantize_state_dict_int8(state_dict: dict[str, Tensor]):
    # Single supported clean-script export format:
    # - per-row int8 for 2D float tensors
    # - per-tensor int8 for other float tensors
    # - exact passthrough for non-floats
    # - passthrough for small float tensors, stored as fp16 to save bytes
    quantized: dict[str, Tensor] = {}
    scales: dict[str, Tensor] = {}
    dtypes: dict[str, str] = {}
    passthrough: dict[str, Tensor] = {}
    passthrough_orig_dtypes: dict[str, str] = {}
    qmeta: dict[str, dict[str, object]] = {}
    stats = dict.fromkeys(
        ("param_count", "num_tensors", "num_float_tensors", "num_nonfloat_tensors", "baseline_tensor_bytes", "int8_payload_bytes"),
        0,
    )

    for name, tensor in state_dict.items():
        t = tensor.detach().to("cpu").contiguous()
        stats["param_count"] += int(t.numel())
        stats["num_tensors"] += 1
        stats["baseline_tensor_bytes"] += tensor_nbytes(t)

        if not t.is_floating_point():
            stats["num_nonfloat_tensors"] += 1
            passthrough[name] = t
            stats["int8_payload_bytes"] += tensor_nbytes(t)
            continue

        # Small float tensors are cheap enough to keep directly. We still downcast
        # fp32/bf16 passthrough tensors to fp16 so metadata does not dominate size.
        if t.numel() <= INT8_KEEP_FLOAT_MAX_NUMEL:
            kept = keep_float_tensor(name, t, passthrough_orig_dtypes)
            passthrough[name] = kept
            stats["int8_payload_bytes"] += tensor_nbytes(kept)
            continue

        stats["num_float_tensors"] += 1
        q, s = quantize_float_tensor(t)
        if s.ndim > 0:
            qmeta[name] = {"scheme": "per_row", "axis": 0}
        quantized[name] = q
        scales[name] = s
        dtypes[name] = str(t.dtype).removeprefix("torch.")
        stats["int8_payload_bytes"] += tensor_nbytes(q) + tensor_nbytes(s)

    obj: dict[str, object] = {
        "__quant_format__": "int8_clean_per_row_v1",
        "quantized": quantized,
        "scales": scales,
        "dtypes": dtypes,
        "passthrough": passthrough,
    }
    if qmeta:
        obj["qmeta"] = qmeta
    if passthrough_orig_dtypes:
        obj["passthrough_orig_dtypes"] = passthrough_orig_dtypes
    return obj, stats

def dequantize_state_dict_int8(obj: dict[str, object]) -> dict[str, Tensor]:
    out: dict[str, Tensor] = {}
    qmeta = obj.get("qmeta", {})
    passthrough_orig_dtypes = obj.get("passthrough_orig_dtypes", {})
    for name, q in obj["quantized"].items():
        dtype = getattr(torch, obj["dtypes"][name])
        s = obj["scales"][name]
        if qmeta.get(name, {}).get("scheme") == "per_row" or s.ndim > 0:
            s = s.to(dtype=torch.float32)
            # Broadcast the saved row scale back across trailing dimensions.
            out[name] = (q.float() * s.view(q.shape[0], *([1] * (q.ndim - 1)))).to(dtype=dtype).contiguous()
        else:
            scale = float(s.item())
            out[name] = (q.float() * scale).to(dtype=dtype).contiguous()
    for name, t in obj["passthrough"].items():
        # Restore small tensors, undoing the temporary fp16 storage cast if needed.
        out_t = t.detach().to("cpu").contiguous()
        orig_dtype = passthrough_orig_dtypes.get(name)
        if isinstance(orig_dtype, str):
            out_t = out_t.to(dtype=getattr(torch, orig_dtype)).contiguous()
        out[name] = out_t
    return out


# -----------------------------
# DATA LOADING 
# -----------------------------

def load_data_shard(file: Path) -> Tensor:
    header_bytes = 256 * np.dtype("<i4").itemsize
    token_bytes = np.dtype("<u2").itemsize
    header = np.fromfile(file, dtype="<i4", count=256)
    # SHARD HEADER INTS & SHARD_MAGIC
    if header.size != 256 or int(header[0]) != 20240520 or int(header[1]) != 1:
        raise ValueError(f"Unexpected shard header for {file}")
    num_tokens = int(header[2])
    expected_size = header_bytes + num_tokens * token_bytes
    if file.stat().st_size != expected_size:
        raise ValueError(f"Shard size mismatch for {file}: expected {expected_size} bytes")
    tokens_np = np.fromfile(file, dtype="<u2", count=num_tokens, offset=header_bytes)
    if tokens_np.size != num_tokens:
        raise ValueError(f"Short read for {file}")
    return torch.from_numpy(tokens_np.astype(np.uint16, copy=False))


class TokenStream:
    # Reads shards sequentially and wraps around forever. The training loop therefore
    # has deterministic, simple streaming behavior with no sampling or workers.
    def __init__(self, pattern: str):
        self.files = [Path(p) for p in sorted(glob.glob(pattern))]
        if not self.files:
            raise FileNotFoundError(f"No files found for pattern: {pattern}")
        self.file_idx = 0
        self.tokens = load_data_shard(self.files[0])
        self.pos = 0

    def _advance_file(self) -> None:
        self.file_idx = (self.file_idx + 1) % len(self.files)
        self.tokens = load_data_shard(self.files[self.file_idx])
        self.pos = 0

    def take(self, n: int) -> Tensor:
        chunks: list[Tensor] = []
        remaining = n
        while remaining > 0:
            avail = self.tokens.numel() - self.pos
            if avail <= 0:
                self._advance_file()
                continue
            k = min(remaining, avail)
            chunks.append(self.tokens[self.pos : self.pos + k])
            self.pos += k
            remaining -= k
        return chunks[0] if len(chunks) == 1 else torch.cat(chunks)


class DistributedTokenLoader:
    # Each call consumes a contiguous chunk from the shared token stream, then slices out
    # one disjoint span per rank. The extra "+1" token lets us build (x, y) by shifting.
    def __init__(self, pattern: str, rank: int, world_size: int, device: torch.device):
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self.stream = TokenStream(pattern)

    def next_batch(self, global_tokens: int, seq_len: int, grad_accum_steps: int) -> tuple[Tensor, Tensor]:
        local_tokens = global_tokens // (self.world_size * grad_accum_steps)
        per_rank_span = local_tokens + 1
        chunk = self.stream.take(per_rank_span * self.world_size)
        start = self.rank * per_rank_span
        local = chunk[start : start + per_rank_span].to(dtype=torch.int64)
        x = local[:-1].reshape(-1, seq_len)
        y = local[1:].reshape(-1, seq_len)
        return x.to(self.device, non_blocking=True), y.to(self.device, non_blocking=True)

# -----------------------------
# TRANSFORMER MODULES
# -----------------------------

class RMSNorm(nn.Module):
    def __init__(self, eps: float | None = None):
        super().__init__()
        self.eps = eps

    def forward(self, x: Tensor) -> Tensor:
        return F.rms_norm(x, (x.size(-1),), eps=self.eps)


class CastedLinear(nn.Linear):
    # Keep weights in fp32 for optimizer/state quality, cast at matmul time for bf16 compute.
    def forward(self, x: Tensor) -> Tensor:
        bias = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, self.weight.to(x.dtype), bias)


def restore_low_dim_params_to_fp32(module: nn.Module) -> None:
    # Keep small/control parameters in fp32 even when the model body runs in bf16.
    with torch.no_grad():
        for name, param in module.named_parameters():
            if (param.ndim < 2 or any(pattern in name for pattern in CONTROL_TENSOR_NAME_PATTERNS)) and param.dtype != torch.float32:
                param.data = param.data.float()


class Rotary(nn.Module):
    # Caches cos/sin tables per sequence length on the current device.
    def __init__(self, dim: int, base: float = 10000.0):
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._seq_len_cached = 0
        self._cos_cached: Tensor | None = None
        self._sin_cached: Tensor | None = None

    def forward(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        if (
            self._cos_cached is None
            or self._sin_cached is None
            or self._seq_len_cached < seq_len
            or self._cos_cached.device != device
        ):
            t = torch.arange(seq_len, device=device, dtype=self.inv_freq.dtype)
            freqs = torch.outer(t, self.inv_freq.to(device))
            self._cos_cached = freqs.cos()[None, None, :, :]
            self._sin_cached = freqs.sin()[None, None, :, :]
            self._seq_len_cached = seq_len
        return self._cos_cached[:, :, :seq_len, :].to(dtype=dtype), self._sin_cached[:, :, :seq_len, :].to(dtype=dtype)


def apply_rotary_emb(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    half = x.size(-1) // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat((x1 * cos + x2 * sin, x1 * (-sin) + x2 * cos), dim=-1)


class LowRankAdapter(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int, alpha: float, cond_dim: int):
        super().__init__()
        self.scale = alpha / max(rank, 1)
        self.down = nn.Linear(in_features, rank, bias=False)
        self.up = nn.Linear(rank, out_features, bias=False)
        self.cond_gate = nn.Linear(cond_dim, rank, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.cond_gate.weight)

    def forward(self, x: Tensor, doc_state: Tensor | None) -> Tensor:
        low_rank = self.down(x)
        if doc_state is not None:
            if doc_state.ndim == 1:
                doc_state = doc_state.unsqueeze(0)
            gate = 1.0 + torch.tanh(self.cond_gate(doc_state)).to(dtype=low_rank.dtype)
            low_rank = low_rank * gate[:, None, :]
        return self.up(low_rank) * self.scale


class ConditionedAttentionAdapter(nn.Module):
    def __init__(self, dim: int, kv_dim: int, rank: int, alpha: float, cond_dim: int):
        super().__init__()
        self.q_delta = LowRankAdapter(dim, dim, rank, alpha, cond_dim)
        self.k_delta = LowRankAdapter(dim, kv_dim, rank, alpha, cond_dim)
        self.v_delta = LowRankAdapter(dim, kv_dim, rank, alpha, cond_dim)
        self.out_delta = LowRankAdapter(dim, dim, rank, alpha, cond_dim)

    def reset_parameters(self) -> None:
        self.q_delta.reset_parameters()
        self.k_delta.reset_parameters()
        self.v_delta.reset_parameters()
        self.out_delta.reset_parameters()


def select_adapter_blocks(total_blocks: int, num_layers: int) -> tuple[int, ...]:
    num_layers = max(1, min(num_layers, total_blocks))
    if num_layers == total_blocks:
        return tuple(range(total_blocks))
    block_ids: list[int] = []
    seen: set[int] = set()
    denom = max(num_layers - 1, 1)
    for i in range(num_layers):
        block_idx = int(round(i * (total_blocks - 1) / denom))
        if block_idx not in seen:
            block_ids.append(block_idx)
            seen.add(block_idx)
    if len(block_ids) < num_layers:
        for block_idx in range(total_blocks - 1, -1, -1):
            if block_idx not in seen:
                block_ids.append(block_idx)
                seen.add(block_idx)
            if len(block_ids) == num_layers:
                break
    return tuple(sorted(block_ids))


class DocumentConditioner(nn.Module):
    def __init__(self, model: "GPT", rank: int, alpha: float, num_layers: int, state_momentum: float):
        super().__init__()
        self.state_dim = model.tok_emb.embedding_dim
        self.state_momentum = min(max(state_momentum, 0.0), 0.999)
        total_blocks = len(model.blocks)
        self.active_block_ids = select_adapter_blocks(total_blocks, num_layers)
        self.attn_adapters = nn.ModuleDict(
            {
                str(block_idx): ConditionedAttentionAdapter(
                    self.state_dim,
                    model.blocks[block_idx].attn.c_v.weight.shape[0],
                    rank,
                    alpha,
                    self.state_dim,
                )
                for block_idx in self.active_block_ids
            }
        )
        self.logit_delta = LowRankAdapter(
            self.state_dim,
            model.tok_emb.num_embeddings,
            rank,
            alpha,
            self.state_dim,
        )

    def reset_parameters(self) -> None:
        for adapter in self.attn_adapters.values():
            adapter.reset_parameters()
        self.logit_delta.reset_parameters()

    def initial_state(self, device: torch.device) -> Tensor:
        return torch.zeros(1, self.state_dim, device=device, dtype=torch.float32)

    def attn_for_block(self, block_idx: int) -> ConditionedAttentionAdapter | None:
        key = str(block_idx)
        return self.attn_adapters[key] if key in self.attn_adapters else None

    @torch.no_grad()
    def update_state(self, doc_state: Tensor, hidden: Tensor, start: int, stop: int) -> Tensor:
        if stop <= start:
            return doc_state
        summary = hidden[start:stop].float().mean(dim=0, keepdim=True)
        summary = F.rms_norm(summary, (summary.size(-1),))
        if doc_state.numel() == 0:
            return summary
        return torch.lerp(doc_state, summary, 1.0 - self.state_momentum)


try:
    _SDPA_SUPPORTS_ENABLE_GQA = "enable_gqa" in inspect.signature(F.scaled_dot_product_attention).parameters
except (TypeError, ValueError):
    _SDPA_SUPPORTS_ENABLE_GQA = False


def scaled_dot_product_attention_gqa(q: Tensor, k: Tensor, v: Tensor, is_causal: bool = True) -> Tensor:
    if _SDPA_SUPPORTS_ENABLE_GQA:
        return F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=None,
            is_causal=is_causal,
            enable_gqa=(q.size(1) != k.size(1)),
        )
    if q.size(1) != k.size(1):
        repeat = q.size(1) // k.size(1)
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=None, is_causal=is_causal)


_STREAM_MASK_CACHE: dict[tuple[int, int, int, str, int | None], Tensor] = {}


def build_streaming_causal_mask(q_len: int, kv_len: int, past_len: int, device: torch.device) -> Tensor:
    key = (q_len, kv_len, past_len, device.type, device.index)
    cached = _STREAM_MASK_CACHE.get(key)
    if cached is not None:
        return cached
    q_positions = torch.arange(q_len, device=device)[:, None]
    k_positions = torch.arange(kv_len, device=device)[None, :]
    mask = k_positions <= (past_len + q_positions)
    _STREAM_MASK_CACHE[key] = mask
    return mask


def scaled_dot_product_attention_gqa_streaming(q: Tensor, k: Tensor, v: Tensor, past_len: int) -> Tensor:
    attn_mask = build_streaming_causal_mask(q.size(-2), k.size(-2), past_len, q.device)
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
        if _SDPA_SUPPORTS_ENABLE_GQA:
            return F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attn_mask,
                is_causal=False,
                enable_gqa=(q.size(1) != k.size(1)),
            )
        if q.size(1) != k.size(1):
            repeat = q.size(1) // k.size(1)
            k = k.repeat_interleave(repeat, dim=1)
            v = v.repeat_interleave(repeat, dim=1)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)


@dataclass
class AttentionKVCache:
    k: Tensor
    v: Tensor
    next_pos: int = 0


class CausalSelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_kv_heads: int,
        rope_base: float,
        qk_gain_init: float,
    ):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("model_dim must be divisible by num_heads")
        if num_heads % num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = dim // num_heads
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        kv_dim = self.num_kv_heads * self.head_dim
        self.c_q = CastedLinear(dim, dim, bias=False)
        self.c_k = CastedLinear(dim, kv_dim, bias=False)
        self.c_v = CastedLinear(dim, kv_dim, bias=False)
        self.proj = CastedLinear(dim, dim, bias=False)
        self.proj._zero_init = True
        self.q_gain = nn.Parameter(torch.full((num_heads,), qk_gain_init, dtype=torch.float32))
        self.rotary = Rotary(self.head_dim, base=rope_base)

    def project_qkv(
        self,
        x: Tensor,
        adapter: ConditionedAttentionAdapter | None = None,
        doc_state: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        bsz, seqlen, _ = x.shape
        q = self.c_q(x)
        k = self.c_k(x)
        v = self.c_v(x)
        if adapter is not None:
            q = q + adapter.q_delta(x, doc_state)
            k = k + adapter.k_delta(x, doc_state)
            v = v + adapter.v_delta(x, doc_state)
        q = q.reshape(bsz, seqlen, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(bsz, seqlen, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(bsz, seqlen, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q = F.rms_norm(q, (q.size(-1),))
        k = F.rms_norm(k, (k.size(-1),))
        return q, k, v

    def forward(
        self,
        x: Tensor,
        adapter: ConditionedAttentionAdapter | None = None,
        doc_state: Tensor | None = None,
    ) -> Tensor:
        bsz, seqlen, dim = x.shape
        q, k, v = self.project_qkv(x, adapter=adapter, doc_state=doc_state)
        cos, sin = self.rotary(seqlen, x.device, q.dtype)
        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)
        q = q * self.q_gain.to(dtype=q.dtype)[None, :, None, None]
        y = scaled_dot_product_attention_gqa(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().reshape(bsz, seqlen, dim)
        out = self.proj(y)
        if adapter is not None:
            out = out + adapter.out_delta(y, doc_state)
        return out

    def forward_stream(
        self,
        x: Tensor,
        cache: AttentionKVCache | None = None,
        adapter: ConditionedAttentionAdapter | None = None,
        doc_state: Tensor | None = None,
        kv_dtype: torch.dtype = torch.bfloat16,
        max_seq_len: int | None = None,
    ) -> tuple[Tensor, AttentionKVCache]:
        bsz, seqlen, dim = x.shape
        if bsz != 1:
            raise ValueError(f"KV-cached streaming only supports batch size 1, got {bsz}")
        if max_seq_len is not None and max_seq_len <= 0:
            raise ValueError(f"max_seq_len must be positive when provided, got {max_seq_len}")
        q, k_raw, v = self.project_qkv(x, adapter=adapter, doc_state=doc_state)

        past_k = None if cache is None else cache.k
        past_v = None if cache is None else cache.v
        next_pos = 0 if cache is None else int(cache.next_pos)
        past_len_total = 0 if past_k is None else int(past_k.size(-2))
        if max_seq_len is None:
            keep_past = past_len_total
        else:
            keep_past = max(max_seq_len - seqlen, 0)
            keep_past = min(keep_past, past_len_total)
        if past_k is not None and keep_past > 0:
            past_k = past_k[:, :, -keep_past:, :]
            past_v = past_v[:, :, -keep_past:, :]
        else:
            past_k = None
            past_v = None
            keep_past = 0

        curr_stop = next_pos + seqlen
        cos, sin = self.rotary(curr_stop, x.device, q.dtype)
        curr_cos = cos[:, :, next_pos:curr_stop, :]
        curr_sin = sin[:, :, next_pos:curr_stop, :]
        q = apply_rotary_emb(q, curr_cos, curr_sin)
        curr_k = apply_rotary_emb(k_raw, curr_cos, curr_sin)
        q = q * self.q_gain.to(dtype=q.dtype)[None, :, None, None]
        if past_k is not None:
            all_k = torch.cat((past_k.to(device=x.device, dtype=q.dtype), curr_k), dim=-2)
            all_v = torch.cat((past_v.to(device=x.device, dtype=v.dtype), v), dim=-2)
        else:
            all_k = curr_k
            all_v = v
        y = scaled_dot_product_attention_gqa_streaming(q, all_k, all_v, past_len=keep_past)
        y = y.transpose(1, 2).contiguous().reshape(bsz, seqlen, dim)
        out = self.proj(y)
        if adapter is not None:
            out = out + adapter.out_delta(y, doc_state)

        cached_k = curr_k.detach().to(dtype=kv_dtype)
        cached_v = v.detach().to(dtype=kv_dtype)
        if past_k is not None:
            cached_k = torch.cat((past_k.to(dtype=kv_dtype), cached_k), dim=-2)
            cached_v = torch.cat((past_v.to(dtype=kv_dtype), cached_v), dim=-2)
        if max_seq_len is not None and cached_k.size(-2) > max_seq_len:
            cached_k = cached_k[:, :, -max_seq_len:, :]
            cached_v = cached_v[:, :, -max_seq_len:, :]
        return out, AttentionKVCache(k=cached_k.contiguous(), v=cached_v.contiguous(), next_pos=curr_stop)


class MLP(nn.Module):
    # relu^2 MLP from the original modded-nanogpt setup
    def __init__(self, dim: int, mlp_mult: int):
        super().__init__()
        hidden = mlp_mult * dim
        self.fc = CastedLinear(dim, hidden, bias=False)
        self.proj = CastedLinear(hidden, dim, bias=False)
        self.proj._zero_init = True

    def forward(self, x: Tensor) -> Tensor:
        x = torch.relu(self.fc(x))
        return self.proj(x.square())


class Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        num_kv_heads: int,
        mlp_mult: int,
        rope_base: float,
        qk_gain_init: float,
    ):
        super().__init__()
        self.attn_norm = RMSNorm()
        self.mlp_norm = RMSNorm()
        self.attn = CausalSelfAttention(dim, num_heads, num_kv_heads, rope_base, qk_gain_init)
        self.mlp = MLP(dim, mlp_mult)
        self.attn_scale = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.mlp_scale = nn.Parameter(torch.ones(dim, dtype=torch.float32))
        self.resid_mix = nn.Parameter(torch.stack((torch.ones(dim), torch.zeros(dim))).float())

    def forward(
        self,
        x: Tensor,
        x0: Tensor,
        attn_adapter: ConditionedAttentionAdapter | None = None,
        doc_state: Tensor | None = None,
    ) -> Tensor:
        mix = self.resid_mix.to(dtype=x.dtype)
        x = mix[0][None, None, :] * x + mix[1][None, None, :] * x0
        attn_out = self.attn(self.attn_norm(x), adapter=attn_adapter, doc_state=doc_state)
        x = x + self.attn_scale.to(dtype=x.dtype)[None, None, :] * attn_out
        x = x + self.mlp_scale.to(dtype=x.dtype)[None, None, :] * self.mlp(self.mlp_norm(x))
        return x

    def forward_stream(
        self,
        x: Tensor,
        x0: Tensor,
        cache: AttentionKVCache | None = None,
        attn_adapter: ConditionedAttentionAdapter | None = None,
        doc_state: Tensor | None = None,
        kv_dtype: torch.dtype = torch.bfloat16,
        max_seq_len: int | None = None,
    ) -> tuple[Tensor, AttentionKVCache]:
        mix = self.resid_mix.to(dtype=x.dtype)
        x = mix[0][None, None, :] * x + mix[1][None, None, :] * x0
        attn_out, next_cache = self.attn.forward_stream(
            self.attn_norm(x),
            cache=cache,
            adapter=attn_adapter,
            doc_state=doc_state,
            kv_dtype=kv_dtype,
            max_seq_len=max_seq_len,
        )
        x = x + self.attn_scale.to(dtype=x.dtype)[None, None, :] * attn_out
        x = x + self.mlp_scale.to(dtype=x.dtype)[None, None, :] * self.mlp(self.mlp_norm(x))
        return x, next_cache


class GPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        num_layers: int,
        model_dim: int,
        num_heads: int,
        num_kv_heads: int,
        mlp_mult: int,
        tie_embeddings: bool,
        tied_embed_init_std: float,
        logit_softcap: float,
        rope_base: float,
        qk_gain_init: float,
    ):
        super().__init__()
        if logit_softcap <= 0.0:
            raise ValueError(f"logit_softcap must be positive, got {logit_softcap}")
        self.tie_embeddings = tie_embeddings
        self.tied_embed_init_std = tied_embed_init_std
        self.logit_softcap = logit_softcap
        self.tok_emb = nn.Embedding(vocab_size, model_dim)
        self.num_encoder_layers = num_layers // 2
        self.num_decoder_layers = num_layers - self.num_encoder_layers
        self.num_skip_weights = min(self.num_encoder_layers, self.num_decoder_layers)
        self.skip_weights = nn.Parameter(torch.ones(self.num_skip_weights, model_dim, dtype=torch.float32))
        self.blocks = nn.ModuleList(
            [
                Block(
                    model_dim,
                    num_heads,
                    num_kv_heads,
                    mlp_mult,
                    rope_base,
                    qk_gain_init,
                )
                for i in range(num_layers)
            ]
        )
        self.final_norm = RMSNorm()
        self.lm_head = None if tie_embeddings else CastedLinear(model_dim, vocab_size, bias=False)
        if self.lm_head is not None:
            self.lm_head._zero_init = True
        self._init_weights()

    def _init_weights(self) -> None:
        if self.tie_embeddings:
            nn.init.normal_(self.tok_emb.weight, mean=0.0, std=self.tied_embed_init_std)
        for module in self.modules():
            if isinstance(module, nn.Linear) and getattr(module, "_zero_init", False):
                nn.init.zeros_(module.weight)

    def forward(self, input_ids: Tensor, target_ids: Tensor) -> Tensor:
        logits = self.forward_logits(input_ids).reshape(-1, self.tok_emb.num_embeddings)
        targets = target_ids.reshape(-1)
        return F.cross_entropy(logits.float(), targets, reduction="mean")

    def forward_features(
        self,
        input_ids: Tensor,
        conditioner: DocumentConditioner | None = None,
        doc_state: Tensor | None = None,
    ) -> Tensor:
        x = self.tok_emb(input_ids)
        x = F.rms_norm(x, (x.size(-1),))
        x0 = x
        skips: list[Tensor] = []

        # First half stores skips; second half reuses them in reverse order.
        for i in range(self.num_encoder_layers):
            x = self.blocks[i](
                x,
                x0,
                attn_adapter=None if conditioner is None else conditioner.attn_for_block(i),
                doc_state=doc_state,
            )
            skips.append(x)
        for i in range(self.num_decoder_layers):
            if skips:
                x = x + self.skip_weights[i].to(dtype=x.dtype)[None, None, :] * skips.pop()
            block_idx = self.num_encoder_layers + i
            x = self.blocks[block_idx](
                x,
                x0,
                attn_adapter=None if conditioner is None else conditioner.attn_for_block(block_idx),
                doc_state=doc_state,
            )
        return self.final_norm(x)

    def forward_features_stream(
        self,
        input_ids: Tensor,
        kv_cache: list[AttentionKVCache | None] | None = None,
        conditioner: DocumentConditioner | None = None,
        doc_state: Tensor | None = None,
        kv_dtype: torch.dtype = torch.bfloat16,
        max_seq_len: int | None = None,
    ) -> tuple[Tensor, list[AttentionKVCache]]:
        x = self.tok_emb(input_ids)
        x = F.rms_norm(x, (x.size(-1),))
        x0 = x
        skips: list[Tensor] = []
        caches = [None] * len(self.blocks) if kv_cache is None else list(kv_cache)
        if len(caches) != len(self.blocks):
            raise ValueError(f"Expected {len(self.blocks)} KV cache entries, got {len(caches)}")

        for i in range(self.num_encoder_layers):
            x, caches[i] = self.blocks[i].forward_stream(
                x,
                x0,
                cache=caches[i],
                attn_adapter=None if conditioner is None else conditioner.attn_for_block(i),
                doc_state=doc_state,
                kv_dtype=kv_dtype,
                max_seq_len=max_seq_len,
            )
            skips.append(x)
        for i in range(self.num_decoder_layers):
            if skips:
                x = x + self.skip_weights[i].to(dtype=x.dtype)[None, None, :] * skips.pop()
            block_idx = self.num_encoder_layers + i
            x, caches[block_idx] = self.blocks[block_idx].forward_stream(
                x,
                x0,
                cache=caches[block_idx],
                attn_adapter=None if conditioner is None else conditioner.attn_for_block(block_idx),
                doc_state=doc_state,
                kv_dtype=kv_dtype,
                max_seq_len=max_seq_len,
            )
        return self.final_norm(x), caches

    def forward_logits(
        self,
        input_ids: Tensor,
        conditioner: DocumentConditioner | None = None,
        doc_state: Tensor | None = None,
        return_hidden: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        x = self.forward_features(input_ids, conditioner=conditioner, doc_state=doc_state)
        if self.tie_embeddings:
            logits_proj = F.linear(x, self.tok_emb.weight)
        else:
            if self.lm_head is None:
                raise RuntimeError("lm_head is required when tie_embeddings=False")
            logits_proj = self.lm_head(x)
        if conditioner is not None:
            logits_proj = logits_proj + conditioner.logit_delta(x, doc_state)
        logits = self.logit_softcap * torch.tanh(logits_proj / self.logit_softcap)
        if return_hidden:
            return logits, x
        return logits

    def forward_logits_stream(
        self,
        input_ids: Tensor,
        kv_cache: list[AttentionKVCache | None] | None = None,
        conditioner: DocumentConditioner | None = None,
        doc_state: Tensor | None = None,
        kv_dtype: torch.dtype = torch.bfloat16,
        max_seq_len: int | None = None,
        return_hidden: bool = False,
    ) -> tuple[Tensor, list[AttentionKVCache]] | tuple[Tensor, Tensor, list[AttentionKVCache]]:
        x, caches = self.forward_features_stream(
            input_ids,
            kv_cache=kv_cache,
            conditioner=conditioner,
            doc_state=doc_state,
            kv_dtype=kv_dtype,
            max_seq_len=max_seq_len,
        )
        if self.tie_embeddings:
            logits_proj = F.linear(x, self.tok_emb.weight)
        else:
            if self.lm_head is None:
                raise RuntimeError("lm_head is required when tie_embeddings=False")
            logits_proj = self.lm_head(x)
        if conditioner is not None:
            logits_proj = logits_proj + conditioner.logit_delta(x, doc_state)
        logits = self.logit_softcap * torch.tanh(logits_proj / self.logit_softcap)
        if return_hidden:
            return logits, x, caches
        return logits, caches


# -----------------------------
# DOCUMENT-SCOPED EVALUATION
# -----------------------------

def reset_adam_state(optimizer: torch.optim.Optimizer) -> None:
    for group in optimizer.param_groups:
        for param in group["params"]:
            state = optimizer.state.get(param)
            if not state:
                continue
            if "exp_avg" in state:
                state["exp_avg"].zero_()
            if "exp_avg_sq" in state:
                state["exp_avg_sq"].zero_()
            if "max_exp_avg_sq" in state:
                state["max_exp_avg_sq"].zero_()
            if "step" in state:
                if torch.is_tensor(state["step"]):
                    state["step"].zero_()
                else:
                    state["step"] = 0


def make_ttt_optimizer(
    conditioner: DocumentConditioner,
    args: Hyperparameters,
    device: torch.device,
) -> torch.optim.Optimizer:
    kwargs = dict(
        lr=args.ttt_lora_lr,
        betas=(args.beta1, args.beta2),
        eps=1e-10,
    )
    if device.type == "cuda":
        try:
            return torch.optim.Adam(conditioner.parameters(), fused=True, **kwargs)
        except TypeError:
            pass
    return torch.optim.Adam(conditioner.parameters(), **kwargs)


def iter_batched_documents_without_ttt(
    document_spans: list[tuple[int, int]],
    token_budget: int,
) -> list[list[tuple[int, int, int]]]:
    docs = sorted(
        ((doc_stop - doc_start - 1, doc_start, doc_stop) for doc_start, doc_stop in document_spans if doc_stop - doc_start >= 2),
        reverse=True,
    )
    budget = max(1, token_budget)
    batches: list[list[tuple[int, int, int]]] = []
    batch: list[tuple[int, int, int]] = []
    batch_max_pred_tokens = 0
    for pred_tokens, doc_start, doc_stop in docs:
        next_max = max(batch_max_pred_tokens, pred_tokens)
        next_cost = next_max * (len(batch) + 1)
        if batch and next_cost > budget:
            batches.append(batch)
            batch = []
            batch_max_pred_tokens = 0
        batch.append((doc_start, doc_stop, pred_tokens))
        batch_max_pred_tokens = max(batch_max_pred_tokens, pred_tokens)
    if batch:
        batches.append(batch)
    return batches


def eval_documents_without_ttt(
    args: Hyperparameters,
    base_model: GPT,
    device: torch.device,
    all_val_tokens: Tensor,
    document_spans: list[tuple[int, int]],
    base_bytes_lut: Tensor,
    has_leading_space_lut: Tensor,
    is_boundary_token_lut: Tensor,
    loss_sum: Tensor,
    byte_count: Tensor,
    token_count: Tensor,
) -> None:
    if not document_spans:
        return
    for batch in iter_batched_documents_without_ttt(document_spans, args.val_batch_size):
        batch_size = len(batch)
        max_pred_tokens = max(pred_tokens for _, _, pred_tokens in batch)
        x = torch.zeros((batch_size, max_pred_tokens), device=device, dtype=torch.int64)
        y = torch.zeros_like(x)
        valid_mask = torch.zeros((batch_size, max_pred_tokens), device=device, dtype=torch.bool)
        for batch_idx, (doc_start, doc_stop, pred_tokens) in enumerate(batch):
            doc = all_val_tokens[doc_start:doc_stop].to(device=device, dtype=torch.int64, non_blocking=True)
            x[batch_idx, :pred_tokens] = doc[:-1]
            y[batch_idx, :pred_tokens] = doc[1:]
            valid_mask[batch_idx, :pred_tokens] = True
        with torch.inference_mode():
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = base_model.forward_logits(x)
                losses = token_nll(logits, y)
        prev_ids = x[valid_mask]
        tgt_ids = y[valid_mask]
        token_bytes = base_bytes_lut[tgt_ids].to(torch.float64)
        token_bytes += (has_leading_space_lut[tgt_ids] & ~is_boundary_token_lut[prev_ids]).to(torch.float64)
        loss_sum += losses[valid_mask].to(torch.float64).sum()
        byte_count += token_bytes.sum()
        token_count += float(sum(pred_tokens for _, _, pred_tokens in batch))


def eval_val_document_ttt_windowed(
    args: Hyperparameters,
    base_model: GPT,
    rank: int,
    world_size: int,
    device: torch.device,
    all_val_tokens: Tensor,
    document_spans: list[tuple[int, int]],
    base_bytes_lut: Tensor,
    has_leading_space_lut: Tensor,
    is_boundary_token_lut: Tensor,
) -> tuple[float, float]:
    loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    token_count = torch.zeros((), device=device, dtype=torch.float64)
    byte_count = torch.zeros((), device=device, dtype=torch.float64)
    my_docs = take_rank_slice(document_spans, rank, world_size)
    direct_docs = [span for span in my_docs if span[1] - span[0] - 1 <= args.doc_eval_seq_len]
    ttt_docs = [span for span in my_docs if span[1] - span[0] - 1 > args.doc_eval_seq_len]
    was_training = base_model.training
    base_model.eval()
    requires_grad = [param.requires_grad for param in base_model.parameters()]
    for param in base_model.parameters():
        param.requires_grad_(False)

    # These documents never trigger a TTT optimizer step, so batched plain eval is exact.
    eval_documents_without_ttt(
        args,
        base_model,
        device,
        all_val_tokens,
        direct_docs,
        base_bytes_lut,
        has_leading_space_lut,
        is_boundary_token_lut,
        loss_sum,
        byte_count,
        token_count,
    )

    conditioner = DocumentConditioner(
        base_model,
        rank=args.ttt_lora_rank,
        alpha=args.ttt_lora_alpha,
        num_layers=args.ttt_lora_layers,
        state_momentum=args.ttt_state_momentum,
    ).to(device)
    optimizer = make_ttt_optimizer(conditioner, args, device)

    try:
        for doc_start, doc_stop in ttt_docs:
            doc = all_val_tokens[doc_start:doc_stop].to(device=device, dtype=torch.int64, non_blocking=True)
            conditioner.reset_parameters()
            reset_adam_state(optimizer)
            doc_state = conditioner.initial_state(device)
            pred_tokens = doc.numel() - 1

            for window in iter_document_windows(
                doc.numel(),
                args.doc_eval_seq_len,
                args.doc_eval_stride,
                args.ttt_adapt_tokens,
            ):
                x = doc[window.window_start : window.window_stop].unsqueeze(0)
                y = doc[window.window_start + 1 : window.window_stop + 1].unsqueeze(0)
                score_stop = window.window_start + window.score_stop
                needs_update = args.ttt_steps_per_stride > 0 and score_stop < pred_tokens
                grad_mode = torch.enable_grad() if needs_update else torch.inference_mode()
                with grad_mode:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        logits, hidden = base_model.forward_logits(
                            x,
                            conditioner=conditioner,
                            doc_state=doc_state,
                            return_hidden=True,
                        )
                        losses = token_nll(logits, y)[0]

                accumulate_scored_span(
                    losses.detach(),
                    x[0],
                    y[0],
                    window.score_start,
                    window.score_stop,
                    base_bytes_lut,
                    has_leading_space_lut,
                    is_boundary_token_lut,
                    loss_sum,
                    byte_count,
                    token_count,
                )
                doc_state = conditioner.update_state(
                    doc_state,
                    hidden.detach()[0],
                    window.adapt_start,
                    window.score_stop,
                )
                if not needs_update:
                    continue

                optimizer.zero_grad(set_to_none=True)
                weighted_ttt_loss(losses, window.adapt_start, window.adapt_stop).backward()
                optimizer.step()
                for _ in range(1, args.ttt_steps_per_stride):
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        extra_logits = base_model.forward_logits(
                            x,
                            conditioner=conditioner,
                            doc_state=doc_state,
                        )
                        extra_losses = token_nll(extra_logits, y)[0]
                    weighted_ttt_loss(extra_losses, window.adapt_start, window.adapt_stop).backward()
                    optimizer.step()
    finally:
        optimizer.zero_grad(set_to_none=True)
        for param, flag in zip(base_model.parameters(), requires_grad, strict=True):
            param.requires_grad_(flag)
        base_model.train(was_training)

    return reduce_validation_totals(loss_sum, token_count, byte_count)


def eval_val_document_ttt_kv_cached(
    args: Hyperparameters,
    base_model: GPT,
    rank: int,
    world_size: int,
    device: torch.device,
    all_val_tokens: Tensor,
    document_spans: list[tuple[int, int]],
    base_bytes_lut: Tensor,
    has_leading_space_lut: Tensor,
    is_boundary_token_lut: Tensor,
) -> tuple[float, float]:
    kv_dtype = resolve_kv_cache_dtype(args.kv_dtype)
    score_block = max(1, args.score_block)
    max_eval_seq_len = max(1, args.max_eval_seq_len)
    loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    token_count = torch.zeros((), device=device, dtype=torch.float64)
    byte_count = torch.zeros((), device=device, dtype=torch.float64)
    my_docs = take_rank_slice(document_spans, rank, world_size)
    was_training = base_model.training
    base_model.eval()
    requires_grad = [param.requires_grad for param in base_model.parameters()]
    for param in base_model.parameters():
        param.requires_grad_(False)
    if max_eval_seq_len < score_block:
        raise ValueError(
            f"MAX_EVAL_SEQ_LEN must be >= SCORE_BLOCK for KV-cached eval; "
            f"got MAX_EVAL_SEQ_LEN={args.max_eval_seq_len} SCORE_BLOCK={args.score_block}"
        )
    prefill_len = min(max(args.prefill_len, score_block), max_eval_seq_len)
    direct_docs = [span for span in my_docs if span[1] - span[0] - 1 <= prefill_len]
    ttt_docs = [span for span in my_docs if span[1] - span[0] - 1 > prefill_len]

    # These documents fit in the initial prefill chunk, so no TTT update ever fires.
    eval_documents_without_ttt(
        args,
        base_model,
        device,
        all_val_tokens,
        direct_docs,
        base_bytes_lut,
        has_leading_space_lut,
        is_boundary_token_lut,
        loss_sum,
        byte_count,
        token_count,
    )

    conditioner = DocumentConditioner(
        base_model,
        rank=args.ttt_lora_rank,
        alpha=args.ttt_lora_alpha,
        num_layers=args.ttt_lora_layers,
        state_momentum=args.ttt_state_momentum,
    ).to(device)
    optimizer = make_ttt_optimizer(conditioner, args, device)

    try:
        for doc_start, doc_stop in ttt_docs:
            doc = all_val_tokens[doc_start:doc_stop].to(device=device, dtype=torch.int64, non_blocking=True)
            pred_tokens = doc.numel() - 1
            if pred_tokens <= 0:
                continue

            conditioner.reset_parameters()
            reset_adam_state(optimizer)
            doc_state = conditioner.initial_state(device)
            kv_cache: list[AttentionKVCache | None] = [None] * len(base_model.blocks)
            cursor = 0
            initial_chunk = min(max(prefill_len, score_block), pred_tokens)

            while cursor < pred_tokens:
                chunk_len = initial_chunk if cursor == 0 else min(score_block, pred_tokens - cursor)
                x = doc[cursor : cursor + chunk_len].unsqueeze(0)
                y = doc[cursor + 1 : cursor + chunk_len + 1].unsqueeze(0)
                adapt_width = min(args.ttt_adapt_tokens, chunk_len)
                adapt_start = chunk_len - adapt_width
                needs_update = args.ttt_steps_per_stride > 0 and cursor + chunk_len < pred_tokens
                grad_mode = torch.enable_grad() if needs_update else torch.inference_mode()
                with grad_mode:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        logits, hidden, next_cache = base_model.forward_logits_stream(
                            x,
                            kv_cache=kv_cache,
                            conditioner=conditioner,
                            doc_state=doc_state,
                            kv_dtype=kv_dtype,
                            max_seq_len=max_eval_seq_len,
                            return_hidden=True,
                        )
                        losses = token_nll(logits, y)[0]

                accumulate_scored_span(
                    losses.detach(),
                    x[0],
                    y[0],
                    0,
                    chunk_len,
                    base_bytes_lut,
                    has_leading_space_lut,
                    is_boundary_token_lut,
                    loss_sum,
                    byte_count,
                    token_count,
                )
                doc_state = conditioner.update_state(
                    doc_state,
                    hidden.detach()[0],
                    adapt_start,
                    chunk_len,
                )
                if not needs_update:
                    kv_cache = next_cache
                    cursor += chunk_len
                    continue

                optimizer.zero_grad(set_to_none=True)
                weighted_ttt_loss(losses, adapt_start, chunk_len).backward()
                optimizer.step()
                for _ in range(1, args.ttt_steps_per_stride):
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        extra_logits, _ = base_model.forward_logits_stream(
                            x,
                            kv_cache=kv_cache,
                            conditioner=conditioner,
                            doc_state=doc_state,
                            kv_dtype=kv_dtype,
                            max_seq_len=max_eval_seq_len,
                        )
                        extra_losses = token_nll(extra_logits, y)[0]
                    weighted_ttt_loss(extra_losses, adapt_start, chunk_len).backward()
                    optimizer.step()
                with torch.inference_mode():
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        _, kv_cache = base_model.forward_features_stream(
                            x,
                            kv_cache=kv_cache,
                            conditioner=conditioner,
                            doc_state=doc_state,
                            kv_dtype=kv_dtype,
                            max_seq_len=max_eval_seq_len,
                        )
                cursor += chunk_len
    finally:
        optimizer.zero_grad(set_to_none=True)
        for param, flag in zip(base_model.parameters(), requires_grad, strict=True):
            param.requires_grad_(flag)
        base_model.train(was_training)

    return reduce_validation_totals(loss_sum, token_count, byte_count)


def eval_val_document_ttt(
    args: Hyperparameters,
    base_model: GPT,
    rank: int,
    world_size: int,
    device: torch.device,
    all_val_tokens: Tensor,
    document_spans: list[tuple[int, int]],
    base_bytes_lut: Tensor,
    has_leading_space_lut: Tensor,
    is_boundary_token_lut: Tensor,
) -> tuple[float, float]:
    if args.ttt_lora_rank <= 0:
        raise ValueError("TTT_LORA_RANK must be positive to enable document test-time training")
    if args.prefill_len <= 0 or args.score_block <= 0 or args.max_eval_seq_len <= 0:
        return eval_val_document_ttt_windowed(
            args,
            base_model,
            rank,
            world_size,
            device,
            all_val_tokens,
            document_spans,
            base_bytes_lut,
            has_leading_space_lut,
            is_boundary_token_lut,
        )
    return eval_val_document_ttt_kv_cached(
        args,
        base_model,
        rank,
        world_size,
        device,
        all_val_tokens,
        document_spans,
        base_bytes_lut,
        has_leading_space_lut,
        is_boundary_token_lut,
    )


# -----------------------------
# TRAINING
# -----------------------------

def main() -> None:
    global zeropower_via_newtonschulz5

    code = Path(__file__).read_text(encoding="utf-8")
    args = Hyperparameters()
    zeropower_via_newtonschulz5 = torch.compile(zeropower_via_newtonschulz5)

    # -----------------------------
    # DISTRIBUTED + CUDA SETUP
    # -----------------------------

    distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size <= 0:
        raise ValueError(f"WORLD_SIZE must be positive, got {world_size}")
    if 8 % world_size != 0:
        raise ValueError(f"WORLD_SIZE={world_size} must divide 8 so grad_accum_steps stays integral")
    grad_accum_steps = 8 // world_size
    grad_scale = 1.0 / grad_accum_steps
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    if distributed:
        dist.init_process_group(backend="nccl", device_id=device)
        dist.barrier()
    master_process = rank == 0

    # Fast math knobs
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    from torch.backends.cuda import enable_cudnn_sdp, enable_flash_sdp, enable_math_sdp, enable_mem_efficient_sdp

    enable_cudnn_sdp(False)
    enable_flash_sdp(True)
    enable_mem_efficient_sdp(False)
    enable_math_sdp(False)

    logfile = None
    if master_process:
        os.makedirs("logs", exist_ok=True)
        logfile = f"logs/{args.run_id}.txt"
        print(logfile)

    def log0(msg: str, console: bool = True) -> None:
        if not master_process:
            return
        if console:
            print(msg)
        if logfile is not None:
            with open(logfile, "a", encoding="utf-8") as f:
                print(msg, file=f)

    if master_process and logfile is not None:
        log0(f"diagnostics_hint: python3 training_diagnostics.py {logfile} --follow")

    log0(code, console=False)
    log0("=" * 100, console=False)
    log0(f"Running Python {sys.version}", console=False)
    log0(f"Running PyTorch {torch.__version__}", console=False)
    log0(
        subprocess.run(["nvidia-smi"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=False).stdout,
        console=False,
    )
    log0("=" * 100, console=False)

    # -----------------------------
    # TOKENIZER + VALIDATION METRIC SETUP
    # -----------------------------

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    if not args.tokenizer_path.endswith(".model"):
        raise ValueError(f"Script only setup for SentencePiece .model file: {args.tokenizer_path}")
    sp = spm.SentencePieceProcessor(model_file=args.tokenizer_path)
    if int(sp.vocab_size()) != args.vocab_size:
        raise ValueError(
            f"VOCAB_SIZE={args.vocab_size} does not match tokenizer vocab_size={int(sp.vocab_size())}"
        )
    dataset_dir = Path(args.data_path).resolve()
    actual_train_files = len(list(dataset_dir.glob("fineweb_train_*.bin")))
    val_all_tokens = load_token_stream(args.val_files)
    usable_val_tokens = ((val_all_tokens.numel() - 1) // args.train_seq_len) * args.train_seq_len
    if usable_val_tokens <= 0:
        raise ValueError(f"Validation split is too short for TRAIN_SEQ_LEN={args.train_seq_len}")
    val_tokens = val_all_tokens[: usable_val_tokens + 1]
    document_spans = find_document_spans(val_all_tokens)
    base_bytes_lut, has_leading_space_lut, is_boundary_token_lut = build_sentencepiece_luts(
        sp, args.vocab_size, device
    )
    freq_bucket_lut = build_frequency_bucket_lut(val_tokens[:-1], args.vocab_size, device)
    log0(f"val_bpb:enabled tokenizer_kind=sentencepiece tokenizer_path={args.tokenizer_path}")
    log0(f"train_loader:dataset:{dataset_dir.name} train_shards:{actual_train_files}")
    log0(f"val_loader:shards pattern={args.val_files} tokens:{val_tokens.numel() - 1}")
    log0(
        f"doc_eval:docs:{len(document_spans)} stride:{args.doc_eval_stride} seq_len:{args.doc_eval_seq_len} "
        f"ttt_rank:{args.ttt_lora_rank} ttt_layers:{args.ttt_lora_layers} "
        f"adapt_tokens:{args.ttt_adapt_tokens} state_momentum:{args.ttt_state_momentum:.3f} "
        f"prefill_len:{args.prefill_len} score_block:{args.score_block} "
        f"kv_dtype:{args.kv_dtype} max_eval_seq_len:{args.max_eval_seq_len}"
    )

    # -----------------------------
    # MODEL + OPTIMIZER SETUP
    # -----------------------------

    base_model = GPT(
        vocab_size=args.vocab_size,
        num_layers=args.num_layers,
        model_dim=args.model_dim,
        num_heads=args.num_heads,
        num_kv_heads=args.num_kv_heads,
        mlp_mult=args.mlp_mult,
        tie_embeddings=args.tie_embeddings,
        tied_embed_init_std=args.tied_embed_init_std,
        logit_softcap=args.logit_softcap,
        rope_base=args.rope_base,
        qk_gain_init=args.qk_gain_init,
    ).to(device).bfloat16()
    for module in base_model.modules():
        if isinstance(module, CastedLinear):
            module.float()
    restore_low_dim_params_to_fp32(base_model)
    compiled_model = torch.compile(base_model, dynamic=False, fullgraph=True)
    model: nn.Module = DDP(compiled_model, device_ids=[local_rank], broadcast_buffers=False) if distributed else compiled_model
    ttt_blocks = select_adapter_blocks(len(base_model.blocks), args.ttt_lora_layers)

    # Optimizer split:
    # - token embedding (Adam) uses EMBED_LR
    # - untied lm_head (Adam) uses HEAD_LR
    # - matrix params in transformer blocks use MATRIX_LR via Muon
    # - vectors/scalars use SCALAR_LR via Adam
    block_named_params = list(base_model.blocks.named_parameters())
    matrix_params = [
        p
        for name, p in block_named_params
        if p.ndim == 2 and not any(pattern in name for pattern in CONTROL_TENSOR_NAME_PATTERNS)
    ]
    scalar_params = [
        p
        for name, p in block_named_params
        if p.ndim < 2 or any(pattern in name for pattern in CONTROL_TENSOR_NAME_PATTERNS)
    ]
    if base_model.skip_weights.numel() > 0:
        scalar_params.append(base_model.skip_weights)
    token_lr = args.tied_embed_lr if args.tie_embeddings else args.embed_lr
    optimizer_tok = torch.optim.Adam(
        [{"params": [base_model.tok_emb.weight], "lr": token_lr, "base_lr": token_lr}],
        betas=(args.beta1, args.beta2),
        eps=args.adam_eps,
        fused=True,
    )
    optimizer_muon = Muon(
        matrix_params,
        lr=args.matrix_lr,
        momentum=args.muon_momentum,
        backend_steps=args.muon_backend_steps,
    )
    for group in optimizer_muon.param_groups:
        group["base_lr"] = args.matrix_lr
    optimizer_scalar = torch.optim.Adam(
        [{"params": scalar_params, "lr": args.scalar_lr, "base_lr": args.scalar_lr}],
        betas=(args.beta1, args.beta2),
        eps=args.adam_eps,
        fused=True,
    )
    optimizers: list[torch.optim.Optimizer] = [optimizer_tok, optimizer_muon, optimizer_scalar]
    if base_model.lm_head is not None:
        optimizer_head = torch.optim.Adam(
            [{"params": [base_model.lm_head.weight], "lr": args.head_lr, "base_lr": args.head_lr}],
            betas=(args.beta1, args.beta2),
            eps=args.adam_eps,
            fused=True,
        )
        optimizers.insert(1, optimizer_head)

    n_params = sum(p.numel() for p in base_model.parameters())
    log0(f"model_params:{n_params}")
    log0(f"world_size:{world_size} grad_accum_steps:{grad_accum_steps}")
    log0("sdp_backends:cudnn=False flash=True mem_efficient=False math=False")
    log0(f"attention_mode:gqa num_heads:{args.num_heads} num_kv_heads:{args.num_kv_heads}")
    log0(f"ttt_adapter_blocks:{','.join(str(idx) for idx in ttt_blocks)}")
    log0(
        f"tie_embeddings:{args.tie_embeddings} embed_lr:{token_lr} "
        f"head_lr:{args.head_lr if base_model.lm_head is not None else 0.0} "
        f"matrix_lr:{args.matrix_lr} scalar_lr:{args.scalar_lr}"
    )
    log0(
        f"train_batch_tokens:{args.train_batch_tokens} train_seq_len:{args.train_seq_len} "
        f"iterations:{args.iterations} warmup_steps:{args.warmup_steps} "
        f"max_wallclock_seconds:{args.max_wallclock_seconds:.3f}"
    )
    log0(f"seed:{args.seed}")

    # -----------------------------
    # DATA LOADER & MODEL WARMUP
    # -----------------------------

    train_loader = DistributedTokenLoader(args.train_files, rank, world_size, device)

    def zero_grad_all() -> None:
        for opt in optimizers:
            opt.zero_grad(set_to_none=True)

    max_wallclock_ms = 1000.0 * args.max_wallclock_seconds if args.max_wallclock_seconds > 0 else None
    online_diag = OnlineDiagnostics(
        iterations=args.iterations,
        train_batch_tokens=args.train_batch_tokens,
        max_wallclock_seconds=args.max_wallclock_seconds,
    )

    def lr_mul(step: int, elapsed_ms: float) -> float:
        if args.warmdown_iters <= 0:
            return 1.0
        if max_wallclock_ms is None:
            warmdown_start = max(args.iterations - args.warmdown_iters, 0)
            return max((args.iterations - step) / max(args.warmdown_iters, 1), 0.0) if warmdown_start <= step < args.iterations else 1.0
        step_ms = elapsed_ms / max(step, 1)
        warmdown_ms = args.warmdown_iters * step_ms
        remaining_ms = max(max_wallclock_ms - elapsed_ms, 0.0)
        return remaining_ms / max(warmdown_ms, 1e-9) if remaining_ms <= warmdown_ms else 1.0

    # Warmup primes the compiled forward/backward/optimizer paths, then we restore the
    # initial weights/optimizer state so measured training starts from the true init.
    if args.warmup_steps > 0:
        initial_model_state = {name: tensor.detach().cpu().clone() for name, tensor in base_model.state_dict().items()}
        initial_optimizer_states = [copy.deepcopy(opt.state_dict()) for opt in optimizers]
        model.train()
        for warmup_step in range(args.warmup_steps):
            zero_grad_all()
            for micro_step in range(grad_accum_steps):
                if distributed:
                    model.require_backward_grad_sync = micro_step == grad_accum_steps - 1
                x, y = train_loader.next_batch(args.train_batch_tokens, args.train_seq_len, grad_accum_steps)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                    warmup_loss = model(x, y)
                (warmup_loss * grad_scale).backward()
            for opt in optimizers:
                opt.step()
            zero_grad_all()
            if args.warmup_steps <= 20 or (warmup_step + 1) % 10 == 0 or warmup_step + 1 == args.warmup_steps:
                log0(f"warmup_step:{warmup_step + 1}/{args.warmup_steps}")
        base_model.load_state_dict(initial_model_state, strict=True)
        for opt, state in zip(optimizers, initial_optimizer_states, strict=True):
            opt.load_state_dict(state)
        zero_grad_all()
        if distributed:
            model.require_backward_grad_sync = True
        train_loader = DistributedTokenLoader(args.train_files, rank, world_size, device)

    # -----------------------------
    # MAIN TRAINING LOOP
    # -----------------------------

    training_time_ms = 0.0
    stop_after_step: int | None = None
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    step = 0
    while True:
        last_step = step == args.iterations or (stop_after_step is not None and step >= stop_after_step)

        should_validate = last_step or (args.val_loss_every > 0 and step % args.val_loss_every == 0)
        if should_validate:
            torch.cuda.synchronize()
            training_time_ms += 1000.0 * (time.perf_counter() - t0)
            val_loss, val_bpb = eval_val(
                args,
                model,
                rank,
                world_size,
                device,
                grad_accum_steps,
                val_tokens,
                base_bytes_lut,
                has_leading_space_lut,
                is_boundary_token_lut,
            )
            log0(
                f"step:{step}/{args.iterations} val_loss:{val_loss:.4f} val_bpb:{val_bpb:.4f} "
                f"train_time:{training_time_ms:.0f}ms step_avg:{training_time_ms / max(step, 1):.2f}ms"
            )
            diag_extra = None
            if args.diag_eval_tokens > 0:
                was_training = base_model.training
                base_model.eval()
                diag_extra = eval_validation_diagnostics(
                    logits_fn=base_model.forward_logits,
                    seq_len=args.train_seq_len,
                    rank=rank,
                    world_size=world_size,
                    device=device,
                    val_tokens=val_tokens,
                    max_eval_tokens=args.diag_eval_tokens,
                    batch_seqs=args.diag_eval_batch_seqs,
                    base_bytes_lut=base_bytes_lut,
                    has_leading_space_lut=has_leading_space_lut,
                    is_boundary_token_lut=is_boundary_token_lut,
                    freq_bucket_lut=freq_bucket_lut,
                )
                base_model.train(was_training)
            emit_diag_json(
                log0,
                online_diag.record_val(
                    step=step,
                    val_loss=val_loss,
                    val_bpb=val_bpb,
                    train_time_ms=training_time_ms,
                    extra_metrics=diag_extra,
                ),
            )
            torch.cuda.synchronize()
            t0 = time.perf_counter()

        if last_step:
            if stop_after_step is not None and step < args.iterations:
                log0(
                    f"stopping_early: wallclock_cap train_time:{training_time_ms:.0f}ms "
                    f"step:{step}/{args.iterations}"
                )
            break

        elapsed_ms = training_time_ms + 1000.0 * (time.perf_counter() - t0)
        scale = lr_mul(step, elapsed_ms)
        zero_grad_all()
        train_loss = torch.zeros((), device=device)
        for micro_step in range(grad_accum_steps):
            if distributed:
                model.require_backward_grad_sync = micro_step == grad_accum_steps - 1
            x, y = train_loader.next_batch(args.train_batch_tokens, args.train_seq_len, grad_accum_steps)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
                loss = model(x, y)
            train_loss += loss.detach()
            (loss * grad_scale).backward()
        train_loss /= grad_accum_steps

        frac = min(step / args.muon_momentum_warmup_steps, 1.0) if args.muon_momentum_warmup_steps > 0 else 1.0
        muon_momentum = (1 - frac) * args.muon_momentum_warmup_start + frac * args.muon_momentum
        for group in optimizer_muon.param_groups:
            group["momentum"] = muon_momentum

        for opt in optimizers:
            for group in opt.param_groups:
                group["lr"] = group["base_lr"] * scale

        grad_metrics = None
        should_collect_heavy_diag = (
            args.diag_heavy_every > 0
            and (step < 10 or step % args.diag_heavy_every == 0 or should_validate)
        )
        if should_collect_heavy_diag:
            grad_metrics = collect_gradient_metrics(base_model.named_parameters())

        if args.grad_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(base_model.parameters(), args.grad_clip_norm)
        for opt in optimizers:
            opt.step()
        zero_grad_all()

        step += 1
        approx_training_time_ms = training_time_ms + 1000.0 * (time.perf_counter() - t0)
        train_loss_for_log = train_loss.detach().clone()
        if distributed:
            dist.all_reduce(train_loss_for_log, op=dist.ReduceOp.SUM)
            train_loss_for_log /= world_size
        should_log_train = (
            args.train_log_every > 0
            and (step <= 10 or step % args.train_log_every == 0 or stop_after_step is not None)
        )
        if should_log_train:
            log0(
                f"step:{step}/{args.iterations} train_loss:{train_loss_for_log.item():.4f} "
                f"train_time:{approx_training_time_ms:.0f}ms step_avg:{approx_training_time_ms / step:.2f}ms"
            )
        emit_diag_json(
            log0,
            online_diag.record_train(
                step=step,
                train_loss=float(train_loss_for_log.item()),
                train_time_ms=approx_training_time_ms,
                lr_scale=scale,
                muon_momentum=muon_momentum,
                grad_metrics=grad_metrics,
            ),
        )

        # Needed to sync whether we've reached the wallclock cap.
        reached_cap = max_wallclock_ms is not None and approx_training_time_ms >= max_wallclock_ms
        if distributed and max_wallclock_ms is not None:
            reached_cap_tensor = torch.tensor(int(reached_cap), device=device)
            dist.all_reduce(reached_cap_tensor, op=dist.ReduceOp.MAX)
            reached_cap = bool(reached_cap_tensor.item())
        if stop_after_step is None and reached_cap:
            stop_after_step = step

    log0(
        f"peak memory allocated: {torch.cuda.max_memory_allocated() // 1024 // 1024} MiB "
        f"reserved: {torch.cuda.max_memory_reserved() // 1024 // 1024} MiB"
    )

    # -----------------------------
    # SERIALIZATION + ROUNDTRIP VALIDATION
    # -----------------------------
    # Save the raw state (useful for debugging/loading in PyTorch directly), then always produce
    # the compressed int8+zlib artifact and validate the round-tripped weights.

    if master_process:
        torch.save(base_model.state_dict(), "final_model.pt")
        model_bytes = os.path.getsize("final_model.pt")
        code_bytes = len(code.encode("utf-8"))
        log0(f"Serialized model: {model_bytes} bytes")
        log0(f"Code size: {code_bytes} bytes")
        log0(f"Total submission size: {model_bytes + code_bytes} bytes")

    quant_obj, quant_stats = quantize_state_dict_int8(base_model.state_dict())
    quant_buf = io.BytesIO()
    torch.save(quant_obj, quant_buf)
    quant_raw = quant_buf.getvalue()
    quant_blob = zlib.compress(quant_raw, level=9)
    quant_raw_bytes = len(quant_raw)
    if master_process:
        with open("final_model.int8.ptz", "wb") as f:
            f.write(quant_blob)
        quant_file_bytes = os.path.getsize("final_model.int8.ptz")
        code_bytes = len(code.encode("utf-8"))
        ratio = quant_stats["baseline_tensor_bytes"] / max(quant_stats["int8_payload_bytes"], 1)
        log0(
            f"Serialized model int8+zlib: {quant_file_bytes} bytes "
            f"(payload:{quant_stats['int8_payload_bytes']} raw_torch:{quant_raw_bytes} payload_ratio:{ratio:.2f}x)"
        )
        log0(f"Total submission size int8+zlib: {quant_file_bytes + code_bytes} bytes")

    if distributed:
        dist.barrier()
    with open("final_model.int8.ptz", "rb") as f:
        quant_blob_disk = f.read()
    quant_state = torch.load(io.BytesIO(zlib.decompress(quant_blob_disk)), map_location="cpu")
    base_model.load_state_dict(dequantize_state_dict_int8(quant_state), strict=True)
    torch.cuda.synchronize()
    t_qeval = time.perf_counter()
    q_val_loss, q_val_bpb = eval_val(
        args,
        model,
        rank,
        world_size,
        device,
        grad_accum_steps,
        val_tokens,
        base_bytes_lut,
        has_leading_space_lut,
        is_boundary_token_lut,
    )
    torch.cuda.synchronize()
    log0(
        f"final_int8_zlib_roundtrip val_loss:{q_val_loss:.4f} val_bpb:{q_val_bpb:.4f} "
        f"eval_time:{1000.0 * (time.perf_counter() - t_qeval):.0f}ms"
    )
    log0(f"final_int8_zlib_roundtrip_exact val_loss:{q_val_loss:.8f} val_bpb:{q_val_bpb:.8f}")

    if args.doc_eval_stride > 0 and args.ttt_lora_rank > 0:
        torch._dynamo.reset()
        torch.cuda.synchronize()
        t_ttt = time.perf_counter()
        eval_mode = "kv_cached" if args.prefill_len > 0 and args.score_block > 0 and args.max_eval_seq_len > 0 else "windowed"
        log0(
            f"doc_ttt_eval_mode:{eval_mode} prefill_len:{args.prefill_len} score_block:{args.score_block} "
            f"max_eval_seq_len:{args.max_eval_seq_len} kv_dtype:{args.kv_dtype}"
        )
        ttt_val_loss, ttt_val_bpb = eval_val_document_ttt(
            args,
            base_model,
            rank,
            world_size,
            device,
            val_all_tokens,
            document_spans,
            base_bytes_lut,
            has_leading_space_lut,
            is_boundary_token_lut,
        )
        torch.cuda.synchronize()
        log0(
            f"final_int8_doc_ttt_lora val_loss:{ttt_val_loss:.4f} val_bpb:{ttt_val_bpb:.4f} "
            f"eval_time:{1000.0 * (time.perf_counter() - t_ttt):.0f}ms"
        )

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
