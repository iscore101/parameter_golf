"""
Generic training diagnostics for autoregressive next-token models.

This module has two roles:
1. Library helpers used by `train_gpt.py` to emit richer structured stats with
   minimal changes to the training loop.
2. A standalone CLI that parses existing logs plus the new structured stats and
   prints a cleaner summary during or after a run.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor, nn

DIAG_JSON_PREFIX = "diag_json:"

TRAIN_LINE_RE = re.compile(
    r"step:(?P<step>\d+)/(?P<iterations>\d+) "
    r"train_loss:(?P<train_loss>[-+0-9.eE]+) "
    r"train_time:(?P<train_time_ms>[-+0-9.eE]+)ms "
    r"step_avg:(?P<step_avg_ms>[-+0-9.eE]+)ms$"
)
VAL_LINE_RE = re.compile(
    r"step:(?P<step>\d+)/(?P<iterations>\d+) "
    r"val_loss:(?P<val_loss>[-+0-9.eE]+) "
    r"val_bpb:(?P<val_bpb>[-+0-9.eE]+) "
    r"train_time:(?P<train_time_ms>[-+0-9.eE]+)ms "
    r"step_avg:(?P<step_avg_ms>[-+0-9.eE]+)ms$"
)
STOP_LINE_RE = re.compile(
    r"stopping_early: wallclock_cap train_time:(?P<train_time_ms>[-+0-9.eE]+)ms "
    r"step:(?P<step>\d+)/(?P<iterations>\d+)$"
)
FINAL_EVAL_RE = re.compile(
    r"final_int8_zlib_roundtrip val_loss:(?P<val_loss>[-+0-9.eE]+) "
    r"val_bpb:(?P<val_bpb>[-+0-9.eE]+) "
    r"eval_time:(?P<eval_time_ms>[-+0-9.eE]+)ms$"
)
PEAK_MEM_RE = re.compile(
    r"peak memory allocated: (?P<allocated_mib>\d+) MiB reserved: (?P<reserved_mib>\d+) MiB$"
)
TRAIN_CFG_RE = re.compile(
    r"train_batch_tokens:(?P<train_batch_tokens>\d+) "
    r"train_seq_len:(?P<train_seq_len>\d+) "
    r"iterations:(?P<iterations>\d+) "
    r"warmup_steps:(?P<warmup_steps>\d+) "
    r"max_wallclock_seconds:(?P<max_wallclock_seconds>[-+0-9.eE]+)$"
)
WORLD_RE = re.compile(r"world_size:(?P<world_size>\d+) grad_accum_steps:(?P<grad_accum_steps>\d+)$")
MODEL_RE = re.compile(r"model_params:(?P<model_params>\d+)")
SEED_RE = re.compile(r"seed:(?P<seed>\d+)$")

POS_BUCKET_NAMES = ("pos_q1", "pos_q2", "pos_q3", "pos_q4")
FREQ_BUCKET_NAMES = ("rare", "mid", "common")
BYTE_BUCKET_NAMES = ("1b", "2to3b", "4pb")
SPARK_CHARS = " .:-=+*#%@"


def safe_div(num: float, den: float) -> float:
    return num / den if den else 0.0


def as_float(value: object, default: float = 0.0) -> float:
    if value is None:
        return default
    return float(value)


def compact_number(value: float) -> str:
    abs_value = abs(value)
    if abs_value >= 1e9:
        return f"{value / 1e9:.2f}B"
    if abs_value >= 1e6:
        return f"{value / 1e6:.2f}M"
    if abs_value >= 1e3:
        return f"{value / 1e3:.2f}k"
    return f"{value:.2f}"


def format_seconds(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes, secs = divmod(seconds, 60.0)
    if minutes < 60:
        return f"{int(minutes)}m {secs:04.1f}s"
    hours, minutes = divmod(minutes, 60.0)
    return f"{int(hours)}h {int(minutes):02d}m {secs:04.1f}s"


def format_optional(value: float | None, fmt: str) -> str:
    return "n/a" if value is None else format(value, fmt)


def mean_or_none(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def linear_slope_per_step(points: Iterable[tuple[int, float]]) -> float | None:
    pts = list(points)
    if len(pts) < 3:
        return None
    xs = [float(x) for x, _ in pts]
    ys = [float(y) for _, y in pts]
    x_mean = statistics.fmean(xs)
    y_mean = statistics.fmean(ys)
    denom = sum((x - x_mean) ** 2 for x in xs)
    if denom <= 0.0:
        return None
    numer = sum((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys, strict=True))
    return numer / denom


def sparkline(values: list[float], width: int = 40, invert: bool = False) -> str:
    if not values:
        return ""
    if len(values) <= width:
        sampled = values
    else:
        sampled = []
        for i in range(width):
            idx = round(i * (len(values) - 1) / max(width - 1, 1))
            sampled.append(values[idx])
    lo = min(sampled)
    hi = max(sampled)
    if math.isclose(lo, hi):
        return SPARK_CHARS[len(SPARK_CHARS) // 2] * len(sampled)
    chars: list[str] = []
    for value in sampled:
        frac = (value - lo) / (hi - lo)
        if invert:
            frac = 1.0 - frac
        idx = min(int(frac * (len(SPARK_CHARS) - 1)), len(SPARK_CHARS) - 1)
        chars.append(SPARK_CHARS[idx])
    return "".join(chars)


def emit_diag_json(log0: Callable[[str, bool], None], record: dict[str, object]) -> None:
    log0(f"{DIAG_JSON_PREFIX}{json.dumps(record, sort_keys=True, separators=(',', ':'))}", console=False)


def build_frequency_bucket_lut(tokens: Tensor, vocab_size: int, device: torch.device) -> Tensor:
    counts = torch.bincount(tokens.to(dtype=torch.int64).cpu(), minlength=vocab_size)
    bucket = torch.zeros(vocab_size, dtype=torch.int64)
    nonzero_ids = torch.nonzero(counts > 0, as_tuple=False).flatten()
    if nonzero_ids.numel() == 0:
        return bucket.to(device)
    sorted_ids = nonzero_ids[torch.argsort(counts[nonzero_ids], descending=True)]
    n_ids = int(sorted_ids.numel())
    common_n = max(1, int(round(0.10 * n_ids)))
    mid_n = max(1, int(round(0.20 * n_ids)))
    common_end = min(common_n, n_ids)
    mid_end = min(common_end + mid_n, n_ids)
    bucket[sorted_ids[:common_end]] = 2
    bucket[sorted_ids[common_end:mid_end]] = 1
    return bucket.to(device)


def collect_gradient_metrics(named_params: Iterable[tuple[str, nn.Parameter]]) -> dict[str, float]:
    grad_sq = 0.0
    param_sq = 0.0
    grad_max_abs = 0.0
    total_numel = 0
    grad_numel = 0
    finite_grad_numel = 0

    for _, param in named_params:
        total_numel += int(param.numel())
        p32 = param.detach().float()
        param_sq += float(torch.sum(p32 * p32).item())
        grad = param.grad
        if grad is None:
            continue
        g32 = grad.detach().float()
        finite = torch.isfinite(g32)
        finite_grad_numel += int(finite.sum().item())
        grad_numel += int(g32.numel())
        if not bool(finite.all().item()):
            g32 = torch.where(finite, g32, torch.zeros_like(g32))
        grad_sq += float(torch.sum(g32 * g32).item())
        grad_max_abs = max(grad_max_abs, float(g32.abs().max().item()))

    grad_norm = math.sqrt(max(grad_sq, 0.0))
    param_norm = math.sqrt(max(param_sq, 0.0))
    return {
        "grad_norm": grad_norm,
        "param_norm": param_norm,
        "grad_to_param": safe_div(grad_norm, param_norm),
        "grad_max_abs": grad_max_abs,
        "missing_grad_frac": safe_div(total_numel - grad_numel, total_numel),
        "grad_finite_frac": safe_div(finite_grad_numel, grad_numel),
    }


def _bucket_reduce(
    losses: Tensor,
    correct: Tensor,
    bucket_ids: Tensor,
    n_buckets: int,
    loss_sum: Tensor,
    count_sum: Tensor,
    acc_sum: Tensor,
) -> None:
    for bucket in range(n_buckets):
        mask = bucket_ids == bucket
        if not bool(mask.any().item()):
            continue
        loss_sum[bucket] += losses[mask].sum().to(torch.float64)
        count_sum[bucket] += float(mask.sum().item())
        acc_sum[bucket] += correct[mask].sum().to(torch.float64)


@torch.no_grad()
def eval_validation_diagnostics(
    *,
    logits_fn: Callable[[Tensor], Tensor],
    seq_len: int,
    rank: int,
    world_size: int,
    device: torch.device,
    val_tokens: Tensor,
    max_eval_tokens: int,
    batch_seqs: int,
    base_bytes_lut: Tensor,
    has_leading_space_lut: Tensor,
    is_boundary_token_lut: Tensor,
    freq_bucket_lut: Tensor,
) -> dict[str, object]:
    total_available = int(val_tokens.numel()) - 1
    if total_available <= 0:
        raise ValueError("Validation tokens are empty")
    usable_tokens = min(max_eval_tokens, total_available)
    usable_tokens = max((usable_tokens // seq_len) * seq_len, seq_len)
    usable_tokens = min(usable_tokens, (total_available // seq_len) * seq_len)
    if usable_tokens <= 0:
        raise ValueError("Diagnostic eval subset is too short for the configured sequence length")

    total_seqs = usable_tokens // seq_len
    seq_start = (total_seqs * rank) // world_size
    seq_end = (total_seqs * (rank + 1)) // world_size

    pos_bucket_template = ((torch.arange(seq_len, device=device) * 4) // max(seq_len, 1)).reshape(1, seq_len)

    scalar_sums = torch.zeros(6, device=device, dtype=torch.float64)
    pos_loss_sum = torch.zeros(4, device=device, dtype=torch.float64)
    pos_count = torch.zeros(4, device=device, dtype=torch.float64)
    pos_acc_sum = torch.zeros(4, device=device, dtype=torch.float64)
    freq_loss_sum = torch.zeros(3, device=device, dtype=torch.float64)
    freq_count = torch.zeros(3, device=device, dtype=torch.float64)
    freq_acc_sum = torch.zeros(3, device=device, dtype=torch.float64)
    byte_loss_sum = torch.zeros(3, device=device, dtype=torch.float64)
    byte_count = torch.zeros(3, device=device, dtype=torch.float64)
    byte_acc_sum = torch.zeros(3, device=device, dtype=torch.float64)

    for batch_seq_start in range(seq_start, seq_end, batch_seqs):
        batch_seq_end = min(batch_seq_start + batch_seqs, seq_end)
        raw_start = batch_seq_start * seq_len
        raw_end = batch_seq_end * seq_len + 1
        local = val_tokens[raw_start:raw_end].to(device=device, dtype=torch.int64, non_blocking=True)
        x = local[:-1].reshape(-1, seq_len)
        y = local[1:].reshape(-1, seq_len)

        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=True):
            logits = logits_fn(x)

        logits_f = logits.float()
        flat_logits = logits_f.reshape(-1, logits_f.size(-1))
        flat_targets = y.reshape(-1)
        flat_losses = F.cross_entropy(flat_logits, flat_targets, reduction="none")
        flat_pred = flat_logits.argmax(dim=-1)
        flat_correct = flat_pred.eq(flat_targets)
        logsumexp = torch.logsumexp(flat_logits, dim=-1)
        top_logits = flat_logits.gather(1, flat_pred.unsqueeze(1)).squeeze(1)
        max_prob = torch.exp(top_logits - logsumexp)
        true_prob = torch.exp(-flat_losses)

        prev_ids = x.reshape(-1)
        token_bytes = base_bytes_lut[flat_targets].to(dtype=torch.int16)
        token_bytes += (has_leading_space_lut[flat_targets] & ~is_boundary_token_lut[prev_ids]).to(dtype=torch.int16)
        byte_bucket_ids = torch.where(token_bytes <= 1, 0, torch.where(token_bytes <= 3, 1, 2)).to(torch.int64)
        pos_bucket_ids = pos_bucket_template.expand_as(y).reshape(-1)
        freq_bucket_ids = freq_bucket_lut[flat_targets]

        scalar_sums[0] += flat_losses.sum().to(torch.float64)
        scalar_sums[1] += float(flat_targets.numel())
        scalar_sums[2] += token_bytes.to(torch.float64).sum()
        scalar_sums[3] += flat_correct.sum().to(torch.float64)
        scalar_sums[4] += true_prob.sum().to(torch.float64)
        scalar_sums[5] += max_prob.sum().to(torch.float64)

        _bucket_reduce(flat_losses, flat_correct, pos_bucket_ids, 4, pos_loss_sum, pos_count, pos_acc_sum)
        _bucket_reduce(flat_losses, flat_correct, freq_bucket_ids, 3, freq_loss_sum, freq_count, freq_acc_sum)
        _bucket_reduce(flat_losses, flat_correct, byte_bucket_ids, 3, byte_loss_sum, byte_count, byte_acc_sum)

    if dist.is_available() and dist.is_initialized():
        for tensor in (
            scalar_sums,
            pos_loss_sum,
            pos_count,
            pos_acc_sum,
            freq_loss_sum,
            freq_count,
            freq_acc_sum,
            byte_loss_sum,
            byte_count,
            byte_acc_sum,
        ):
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)

    token_count = float(scalar_sums[1].item())
    byte_total = float(scalar_sums[2].item())
    subset_loss = safe_div(float(scalar_sums[0].item()), token_count)
    subset_bpb = safe_div(subset_loss, math.log(2.0)) * safe_div(token_count, byte_total)
    pos_losses = [safe_div(float(pos_loss_sum[i].item()), float(pos_count[i].item())) for i in range(4)]
    freq_losses = [safe_div(float(freq_loss_sum[i].item()), float(freq_count[i].item())) for i in range(3)]
    byte_losses = [safe_div(float(byte_loss_sum[i].item()), float(byte_count[i].item())) for i in range(3)]
    pos_acc = [safe_div(float(pos_acc_sum[i].item()), float(pos_count[i].item())) for i in range(4)]
    freq_acc = [safe_div(float(freq_acc_sum[i].item()), float(freq_count[i].item())) for i in range(3)]
    byte_acc = [safe_div(float(byte_acc_sum[i].item()), float(byte_count[i].item())) for i in range(3)]

    return {
        "subset_tokens": int(token_count),
        "subset_loss": subset_loss,
        "subset_bpb": subset_bpb,
        "top1_acc": safe_div(float(scalar_sums[3].item()), token_count),
        "true_token_prob": safe_div(float(scalar_sums[4].item()), token_count),
        "max_prob": safe_div(float(scalar_sums[5].item()), token_count),
        "confidence_gap": safe_div(float(scalar_sums[5].item()), token_count) - safe_div(float(scalar_sums[3].item()), token_count),
        "position_losses": pos_losses,
        "position_acc": pos_acc,
        "frequency_losses": freq_losses,
        "frequency_acc": freq_acc,
        "byte_losses": byte_losses,
        "byte_acc": byte_acc,
        "context_payoff": pos_losses[0] - pos_losses[-1],
        "rare_gap": freq_losses[0] - freq_losses[-1],
    }


@dataclass
class OnlineDiagnostics:
    iterations: int
    train_batch_tokens: int
    max_wallclock_seconds: float
    loss_window: int = 64
    train_loss_alpha: float = 0.1
    recent_train: deque[tuple[int, float]] = field(default_factory=lambda: deque(maxlen=64))
    recent_tokens_per_s: deque[float] = field(default_factory=lambda: deque(maxlen=32))
    train_loss_ema: float | None = None
    best_train_loss: float | None = None
    best_train_step: int = 0
    best_val_bpb: float | None = None
    best_val_step: int = 0
    last_logged_train_time_ms: float | None = None
    last_logged_step: int | None = None

    def __post_init__(self) -> None:
        self.recent_train = deque(maxlen=self.loss_window)
        self.recent_tokens_per_s = deque(maxlen=32)

    def _budget_frac(self, train_time_ms: float, step: int) -> float:
        if self.max_wallclock_seconds > 0:
            return safe_div(train_time_ms, self.max_wallclock_seconds * 1000.0)
        return safe_div(step, max(self.iterations, 1))

    def _train_signals(
        self,
        *,
        step: int,
        slope_per_1k: float | None,
        noise: float | None,
        grad_metrics: dict[str, float] | None,
    ) -> list[str]:
        signals: list[str] = []
        if step <= 10:
            signals.append("warmup")
        if slope_per_1k is not None:
            if slope_per_1k < -0.10:
                signals.append("learning_fast")
            elif slope_per_1k < -0.02:
                signals.append("learning")
            elif abs(slope_per_1k) < 0.01 and step > 100:
                signals.append("plateau_risk")
        if noise is not None and self.train_loss_ema is not None:
            if noise > max(0.05, 0.06 * self.train_loss_ema):
                signals.append("noisy")
            else:
                signals.append("stable")
        if grad_metrics is not None:
            if grad_metrics["grad_finite_frac"] < 1.0:
                signals.append("nonfinite_grad")
            elif grad_metrics["grad_to_param"] > 0.01:
                signals.append("large_update_ratio")
        if not signals:
            signals.append("steady")
        return signals

    def _val_signals(self, record: dict[str, object]) -> list[str]:
        signals: list[str] = []
        context_payoff = as_float(record.get("context_payoff"), 0.0)
        rare_gap = as_float(record.get("rare_gap"), 0.0)
        confidence_gap = as_float(record.get("confidence_gap"), 0.0)
        generalization_gap = as_float(record.get("generalization_gap"), 0.0)
        steps_since_best = int(record.get("steps_since_best_val", 0))

        if context_payoff > 0.12:
            signals.append("context_helping")
        elif context_payoff < -0.02:
            signals.append("context_regressing")

        if rare_gap > 0.35:
            signals.append("rare_tokens_lag")
        if confidence_gap > 0.08:
            signals.append("overconfident")
        elif confidence_gap < -0.10:
            signals.append("underconfident")

        if generalization_gap > 0.20 and steps_since_best > 0:
            signals.append("train_val_gap")
        if not signals:
            signals.append("healthy")
        return signals

    def record_train(
        self,
        *,
        step: int,
        train_loss: float,
        train_time_ms: float,
        lr_scale: float,
        muon_momentum: float,
        grad_metrics: dict[str, float] | None = None,
    ) -> dict[str, object]:
        if self.train_loss_ema is None:
            self.train_loss_ema = train_loss
        else:
            self.train_loss_ema = (1.0 - self.train_loss_alpha) * self.train_loss_ema + self.train_loss_alpha * train_loss

        if self.best_train_loss is None or train_loss < self.best_train_loss:
            self.best_train_loss = train_loss
            self.best_train_step = step

        self.recent_train.append((step, train_loss))
        recent_losses = [loss for _, loss in self.recent_train]
        slope = linear_slope_per_step(self.recent_train)
        slope_per_1k = None if slope is None else slope * 1000.0
        noise = statistics.pstdev(recent_losses) if len(recent_losses) >= 4 else None

        step_time_ms = None
        tokens_per_s = None
        if (
            self.last_logged_train_time_ms is not None
            and self.last_logged_step is not None
            and train_time_ms >= self.last_logged_train_time_ms
            and step > self.last_logged_step
        ):
            step_time_ms = (train_time_ms - self.last_logged_train_time_ms) / (step - self.last_logged_step)
            if step_time_ms > 0:
                tokens_per_s = self.train_batch_tokens * 1000.0 / step_time_ms
                self.recent_tokens_per_s.append(tokens_per_s)
        self.last_logged_train_time_ms = train_time_ms
        self.last_logged_step = step

        record: dict[str, object] = {
            "kind": "train_diag",
            "step": step,
            "iterations": self.iterations,
            "train_loss": train_loss,
            "train_loss_ema": self.train_loss_ema,
            "best_train_loss": self.best_train_loss,
            "best_train_step": self.best_train_step,
            "train_loss_slope_per_1k": slope_per_1k,
            "train_loss_noise": noise,
            "train_time_ms": train_time_ms,
            "step_time_ms": step_time_ms,
            "tokens_per_s": tokens_per_s,
            "rolling_tokens_per_s": mean_or_none(list(self.recent_tokens_per_s)),
            "tokens_seen": step * self.train_batch_tokens,
            "lr_scale": lr_scale,
            "muon_momentum": muon_momentum,
            "budget_frac": self._budget_frac(train_time_ms, step),
        }
        if grad_metrics is not None:
            record.update(grad_metrics)
        record["signals"] = self._train_signals(
            step=step,
            slope_per_1k=slope_per_1k,
            noise=noise,
            grad_metrics=grad_metrics,
        )
        return record

    def record_val(
        self,
        *,
        step: int,
        val_loss: float,
        val_bpb: float,
        train_time_ms: float,
        extra_metrics: dict[str, object] | None = None,
    ) -> dict[str, object]:
        prev_best = self.best_val_bpb
        if prev_best is None or val_bpb < prev_best:
            self.best_val_bpb = val_bpb
            self.best_val_step = step
        steps_since_best = step - self.best_val_step
        record: dict[str, object] = {
            "kind": "val_diag",
            "step": step,
            "iterations": self.iterations,
            "val_loss": val_loss,
            "val_bpb": val_bpb,
            "best_val_bpb": self.best_val_bpb,
            "best_val_step": self.best_val_step,
            "steps_since_best_val": steps_since_best,
            "delta_vs_best_val_bpb": None if self.best_val_bpb is None else val_bpb - self.best_val_bpb,
            "train_loss_ema": self.train_loss_ema,
            "generalization_gap": None if self.train_loss_ema is None else val_loss - self.train_loss_ema,
            "train_time_ms": train_time_ms,
            "budget_frac": self._budget_frac(train_time_ms, step),
        }
        if extra_metrics:
            record.update(extra_metrics)
        record["signals"] = self._val_signals(record)
        return record


@dataclass
class ParsedRun:
    path: Path
    metadata: dict[str, object] = field(default_factory=dict)
    train: list[dict[str, object]] = field(default_factory=list)
    val: list[dict[str, object]] = field(default_factory=list)
    diag_train: list[dict[str, object]] = field(default_factory=list)
    diag_val: list[dict[str, object]] = field(default_factory=list)
    final_eval: dict[str, object] | None = None
    stop_event: dict[str, object] | None = None
    peak_memory: dict[str, object] | None = None

    @property
    def last_step(self) -> int | None:
        candidates: list[int] = []
        if self.train:
            candidates.append(int(self.train[-1]["step"]))
        if self.val:
            candidates.append(int(self.val[-1]["step"]))
        if self.stop_event is not None:
            candidates.append(int(self.stop_event["step"]))
        return max(candidates) if candidates else None

    @property
    def iterations(self) -> int | None:
        if "iterations" in self.metadata:
            return int(self.metadata["iterations"])
        if self.train:
            return int(self.train[-1]["iterations"])
        if self.val:
            return int(self.val[-1]["iterations"])
        if self.stop_event is not None:
            return int(self.stop_event["iterations"])
        return None

    @property
    def status(self) -> str:
        if self.final_eval is not None:
            return "completed"
        if self.stop_event is not None:
            return "stopped_early"
        if self.last_step is not None:
            return "running"
        return "empty"


def _parse_float_dict(match: re.Match[str]) -> dict[str, float]:
    return {key: float(value) for key, value in match.groupdict().items()}


def parse_log(path: str | Path) -> ParsedRun:
    path = Path(path)
    run = ParsedRun(path=path)
    online: OnlineDiagnostics | None = None

    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return run

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        if line.startswith(DIAG_JSON_PREFIX):
            try:
                record = json.loads(line[len(DIAG_JSON_PREFIX) :])
            except json.JSONDecodeError:
                continue
            kind = record.get("kind")
            if kind == "train_diag":
                run.diag_train.append(record)
            elif kind == "val_diag":
                run.diag_val.append(record)
            continue

        match = TRAIN_CFG_RE.match(line)
        if match:
            run.metadata.update(
                {
                    "train_batch_tokens": int(match.group("train_batch_tokens")),
                    "train_seq_len": int(match.group("train_seq_len")),
                    "iterations": int(match.group("iterations")),
                    "warmup_steps": int(match.group("warmup_steps")),
                    "max_wallclock_seconds": float(match.group("max_wallclock_seconds")),
                }
            )
            online = OnlineDiagnostics(
                iterations=int(match.group("iterations")),
                train_batch_tokens=int(match.group("train_batch_tokens")),
                max_wallclock_seconds=float(match.group("max_wallclock_seconds")),
            )
            continue

        match = WORLD_RE.match(line)
        if match:
            run.metadata.update(
                {
                    "world_size": int(match.group("world_size")),
                    "grad_accum_steps": int(match.group("grad_accum_steps")),
                }
            )
            continue

        match = MODEL_RE.match(line)
        if match:
            run.metadata["model_params"] = int(match.group("model_params"))
            continue

        match = SEED_RE.match(line)
        if match:
            run.metadata["seed"] = int(match.group("seed"))
            continue

        match = TRAIN_LINE_RE.match(line)
        if match:
            record = {
                "step": int(match.group("step")),
                "iterations": int(match.group("iterations")),
                "train_loss": float(match.group("train_loss")),
                "train_time_ms": float(match.group("train_time_ms")),
                "step_avg_ms": float(match.group("step_avg_ms")),
            }
            run.train.append(record)
            if online is not None:
                run.diag_train.append(
                    online.record_train(
                        step=record["step"],
                        train_loss=record["train_loss"],
                        train_time_ms=record["train_time_ms"],
                        lr_scale=1.0,
                        muon_momentum=0.0,
                    )
                )
            continue

        match = VAL_LINE_RE.match(line)
        if match:
            record = {
                "step": int(match.group("step")),
                "iterations": int(match.group("iterations")),
                "val_loss": float(match.group("val_loss")),
                "val_bpb": float(match.group("val_bpb")),
                "train_time_ms": float(match.group("train_time_ms")),
                "step_avg_ms": float(match.group("step_avg_ms")),
            }
            run.val.append(record)
            if online is not None:
                run.diag_val.append(
                    online.record_val(
                        step=record["step"],
                        val_loss=record["val_loss"],
                        val_bpb=record["val_bpb"],
                        train_time_ms=record["train_time_ms"],
                    )
                )
            continue

        match = STOP_LINE_RE.match(line)
        if match:
            run.stop_event = {
                "step": int(match.group("step")),
                "iterations": int(match.group("iterations")),
                "train_time_ms": float(match.group("train_time_ms")),
            }
            continue

        match = FINAL_EVAL_RE.match(line)
        if match:
            run.final_eval = {
                "val_loss": float(match.group("val_loss")),
                "val_bpb": float(match.group("val_bpb")),
                "eval_time_ms": float(match.group("eval_time_ms")),
            }
            continue

        match = PEAK_MEM_RE.match(line)
        if match:
            run.peak_memory = {
                "allocated_mib": int(match.group("allocated_mib")),
                "reserved_mib": int(match.group("reserved_mib")),
            }
            continue

    return run


def latest(records: list[dict[str, object]]) -> dict[str, object] | None:
    return records[-1] if records else None


def summarize_signals(records: list[dict[str, object]]) -> list[str]:
    if not records:
        return []
    latest_record = records[-1]
    raw_signals = latest_record.get("signals", [])
    if isinstance(raw_signals, list):
        return [str(signal) for signal in raw_signals]
    return [str(raw_signals)]


def format_bucket_values(prefix: str, names: tuple[str, ...], values: list[float] | None) -> str | None:
    if not values:
        return None
    parts = [f"{name}:{value:.3f}" for name, value in zip(names, values, strict=True)]
    return f"{prefix}: " + " | ".join(parts)


def render_summary(run: ParsedRun) -> str:
    lines: list[str] = [f"Run: {run.path}"]

    last_step = run.last_step
    iterations = run.iterations
    progress = "n/a"
    if last_step is not None and iterations is not None and iterations > 0:
        progress = f"{last_step}/{iterations} ({100.0 * last_step / iterations:.1f}%)"
    lines.append(f"Status: {run.status} | Progress: {progress}")

    train_meta_bits: list[str] = []
    if "train_batch_tokens" in run.metadata:
        train_meta_bits.append(f"batch_tokens={run.metadata['train_batch_tokens']}")
    if "train_seq_len" in run.metadata:
        train_meta_bits.append(f"seq={run.metadata['train_seq_len']}")
    if "world_size" in run.metadata:
        train_meta_bits.append(f"world={run.metadata['world_size']}")
    if "model_params" in run.metadata:
        train_meta_bits.append(f"params={compact_number(float(run.metadata['model_params']))}")
    if "seed" in run.metadata:
        train_meta_bits.append(f"seed={run.metadata['seed']}")
    if train_meta_bits:
        lines.append("Config: " + " | ".join(train_meta_bits))

    train_record = latest(run.diag_train) or latest(run.train)
    val_record = latest(run.diag_val) or latest(run.val)
    best_val = min((float(v["val_bpb"]) for v in run.val), default=None)
    best_val_step = None
    if best_val is not None:
        for item in run.val:
            if math.isclose(float(item["val_bpb"]), best_val):
                best_val_step = int(item["step"])
                break

    if train_record is not None:
        train_bits = [f"last={float(train_record['train_loss']):.4f}"]
        if "train_loss_ema" in train_record and train_record["train_loss_ema"] is not None:
            train_bits.append(f"ema={float(train_record['train_loss_ema']):.4f}")
        if "best_train_loss" in train_record and train_record["best_train_loss"] is not None:
            train_bits.append(
                f"best={float(train_record['best_train_loss']):.4f}@{int(train_record['best_train_step'])}"
            )
        if "train_loss_slope_per_1k" in train_record and train_record["train_loss_slope_per_1k"] is not None:
            train_bits.append(f"trend/1k={float(train_record['train_loss_slope_per_1k']):+.4f}")
        if "train_loss_noise" in train_record and train_record["train_loss_noise"] is not None:
            train_bits.append(f"noise={float(train_record['train_loss_noise']):.4f}")
        if "tokens_per_s" in train_record and train_record["tokens_per_s"] is not None:
            train_bits.append(f"tok/s={compact_number(float(train_record['tokens_per_s']))}")
        elif "rolling_tokens_per_s" in train_record and train_record["rolling_tokens_per_s"] is not None:
            train_bits.append(f"tok/s={compact_number(float(train_record['rolling_tokens_per_s']))}")
        if "step_time_ms" in train_record and train_record["step_time_ms"] is not None:
            train_bits.append(f"step_ms={float(train_record['step_time_ms']):.2f}")
        if "budget_frac" in train_record and train_record["budget_frac"] is not None:
            train_bits.append(f"budget={100.0 * float(train_record['budget_frac']):.1f}%")
        if "grad_norm" in train_record and train_record["grad_norm"] is not None:
            train_bits.append(f"grad={float(train_record['grad_norm']):.3f}")
        if "grad_to_param" in train_record and train_record["grad_to_param"] is not None:
            train_bits.append(f"g/p={float(train_record['grad_to_param']):.5f}")
        lines.append("Train: " + " | ".join(train_bits))

    if val_record is not None:
        val_bits = [f"last_bpb={float(val_record['val_bpb']):.4f}", f"last_loss={float(val_record['val_loss']):.4f}"]
        if best_val is not None and best_val_step is not None:
            val_bits.append(f"best_bpb={best_val:.4f}@{best_val_step}")
        if "generalization_gap" in val_record and val_record["generalization_gap"] is not None:
            val_bits.append(f"gap={float(val_record['generalization_gap']):+.4f}")
        if "context_payoff" in val_record and val_record["context_payoff"] is not None:
            val_bits.append(f"context={float(val_record['context_payoff']):+.4f}")
        if "rare_gap" in val_record and val_record["rare_gap"] is not None:
            val_bits.append(f"rare_gap={float(val_record['rare_gap']):+.4f}")
        if "top1_acc" in val_record and val_record["top1_acc"] is not None:
            val_bits.append(f"acc={100.0 * float(val_record['top1_acc']):.1f}%")
        if "confidence_gap" in val_record and val_record["confidence_gap"] is not None:
            val_bits.append(f"conf_gap={float(val_record['confidence_gap']):+.3f}")
        lines.append("Val: " + " | ".join(val_bits))

    if run.final_eval is not None:
        lines.append(
            "Final: "
            f"bpb={float(run.final_eval['val_bpb']):.4f} | "
            f"loss={float(run.final_eval['val_loss']):.4f} | "
            f"eval={format_seconds(float(run.final_eval['eval_time_ms']) / 1000.0)}"
        )

    if run.peak_memory is not None:
        lines.append(
            "Memory: "
            f"alloc={run.peak_memory['allocated_mib']} MiB | "
            f"reserved={run.peak_memory['reserved_mib']} MiB"
        )

    train_curve = [float(item["train_loss"]) for item in run.train]
    val_curve = [float(item["val_bpb"]) for item in run.val]
    if train_curve:
        lines.append(f"Train curve: {sparkline(train_curve, invert=True)}")
    if val_curve:
        lines.append(f"Val curve:   {sparkline(val_curve, invert=True)}")

    pos_line = None
    freq_line = None
    byte_line = None
    if val_record is not None:
        position_losses = val_record.get("position_losses")
        frequency_losses = val_record.get("frequency_losses")
        byte_losses = val_record.get("byte_losses")
        if isinstance(position_losses, list):
            pos_line = format_bucket_values("Pos loss", POS_BUCKET_NAMES, [float(v) for v in position_losses])
        if isinstance(frequency_losses, list):
            freq_line = format_bucket_values("Freq loss", FREQ_BUCKET_NAMES, [float(v) for v in frequency_losses])
        if isinstance(byte_losses, list):
            byte_line = format_bucket_values("Byte loss", BYTE_BUCKET_NAMES, [float(v) for v in byte_losses])
    for maybe_line in (pos_line, freq_line, byte_line):
        if maybe_line is not None:
            lines.append(maybe_line)

    signal_bits = summarize_signals(run.diag_train) + summarize_signals(run.diag_val)
    if signal_bits:
        ordered = []
        seen: set[str] = set()
        for signal in signal_bits:
            if signal not in seen:
                seen.add(signal)
                ordered.append(signal)
        lines.append("Signals: " + ", ".join(ordered))

    return "\n".join(lines)


def follow_log(path: Path, interval_s: float) -> None:
    last_render = None
    while True:
        summary = render_summary(parse_log(path))
        if summary != last_render:
            if last_render is not None:
                print()
            print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {path}")
            print(summary)
            last_render = summary
        time.sleep(interval_s)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Parse and summarize parameter-golf training logs.")
    parser.add_argument("paths", nargs="+", help="Log file(s) to summarize.")
    parser.add_argument("--follow", action="store_true", help="Refresh the summary while the log is growing.")
    parser.add_argument("--interval", type=float, default=2.0, help="Polling interval for --follow.")
    args = parser.parse_args(argv)

    if args.follow:
        if len(args.paths) != 1:
            raise SystemExit("--follow expects exactly one log path")
        follow_log(Path(args.paths[0]), args.interval)
        return 0

    for idx, raw_path in enumerate(args.paths):
        if idx:
            print()
        print(render_summary(parse_log(raw_path)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
