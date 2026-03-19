# Training With Evals

This is the reference runbook for training `train_gpt.py` together with the
new external diagnostics in `training_diagnostics.py`.

The intended split is:

- `train_gpt.py`
  - Runs training.
  - Emits the normal human-readable train and validation log lines.
  - Also writes structured `diag_json:` lines into the same log file.
- `training_diagnostics.py`
  - Parses both old logs and the new structured records.
  - Prints cleaner summaries during or after a run.
  - Owns the extra eval logic: rolling train health, bucketed validation stats,
    trend/noise estimates, and summary rendering.

The model remains mostly untouched. The diagnostics operate on logits and token
streams, not on architecture-specific internals.

## Files

- Repo training entrypoint:
  - `train_gpt.py`
- Diagnostics/eval parser:
  - `training_diagnostics.py`
- RunPod persistence note in the parent workspace:
  - `../persistent_storage.md`

## Current Branch

The working branch for this setup is:

```bash
codex/evals_testing
```

Recent commits on that branch:

- `0761201` `Add standalone training diagnostics and evals`
- `3353bca` `Add SDPA GQA compatibility fallback`
- `3439e78` `Fix forward_logits output shape`

## What The New Evals Add

Per train step:

- `train_loss_ema`
- `train_loss_slope_per_1k`
- `train_loss_noise`
- `tokens_per_s`
- `step_time_ms`
- `lr_scale`
- `muon_momentum`
- `budget_frac`
- optional heavy stats every `DIAG_HEAVY_EVERY` steps:
  - `grad_norm`
  - `param_norm`
  - `grad_to_param`
  - `grad_max_abs`
  - `missing_grad_frac`
  - `grad_finite_frac`

Per validation checkpoint:

- full `val_loss`
- full `val_bpb`
- subset diagnostic eval:
  - `subset_loss`
  - `subset_bpb`
  - `top1_acc`
  - `true_token_prob`
  - `max_prob`
  - `confidence_gap`
  - `position_losses`
  - `frequency_losses`
  - `byte_losses`
  - `context_payoff`
  - `rare_gap`
  - `signals`

## Bucket Definitions

The parser prints three bucket families.

### Position Buckets

These are equal-width position quartiles inside the sequence window:

- `pos_q1`
- `pos_q2`
- `pos_q3`
- `pos_q4`

For `TRAIN_SEQ_LEN=1024`, that is approximately:

- `pos_q1`: tokens `0-255`
- `pos_q2`: tokens `256-511`
- `pos_q3`: tokens `512-767`
- `pos_q4`: tokens `768-1023`

Interpretation:

- If later buckets are easier than earlier buckets, context is helping.
- `context_payoff = pos_q1_loss - pos_q4_loss`
  - positive: later positions are easier
  - near zero: little context gain
  - negative: later positions are slightly worse

### Frequency Buckets

These are token-type buckets built once from validation-token counts:

- `common`: top 10% most frequent token IDs
- `mid`: next 20%
- `rare`: everything else

Interpretation:

- `rare_gap = rare_loss - common_loss`
- large positive `rare_gap` means the tail is lagging badly

### Byte Buckets

These use the same effective byte-count logic as challenge BPB accounting:

- `1b`: `<=1` byte
- `2to3b`: `2-3` bytes
- `4pb`: `4+` bytes

Note: `4pb` is just the current label string; it really means `4+ bytes`.

## RunPod Setup

The SSH host and port change between pod runs. The persistent volume does not.

Before reconnecting:

1. Open the RunPod `Connect` tab.
2. Copy the current SSH host and port.
3. SSH in with the local RunPod key:

```bash
ssh root@<POD_IP> -p <PORT> -i ~/.ssh/id_ed25519_runpod
```

After SSH:

```bash
mount | grep " /workspace "
df -h /workspace
ls -la /workspace
```

You want to see:

- `/workspace` mounted
- `/workspace/parameter-golf` present
- `/workspace/persistent_storage.md` present

### Current Persistent Data Paths

From `../persistent_storage.md`, the useful stable paths are:

```bash
/workspace/parameter-golf/data/datasets/fineweb10B_sp1024
/workspace/parameter-golf/data/tokenizers/fineweb_1024_bpe.model
/workspace/run_logs
```

## Getting The Code Onto RunPod

Use an isolated clone instead of modifying the persistent working repo in place.

```bash
git clone --branch codex/evals_testing --single-branch \
  https://github.com/iscore101/parameter_golf.git \
  /workspace/parameter-golf-codex-evals-testing
```

Then:

```bash
cd /workspace/parameter-golf-codex-evals-testing
python3 -m py_compile train_gpt.py training_diagnostics.py
git rev-parse --short HEAD
```

## Main Commands

### 1xH100 Smoke Run

This is the exact short smoke run used on 2026-03-19 to validate the eval flow:

```bash
cd /workspace/parameter-golf-codex-evals-testing

RUN_ID=evals_smoke_1xh100_20260319c \
DATA_PATH=/workspace/parameter-golf/data/datasets/fineweb10B_sp1024 \
TOKENIZER_PATH=/workspace/parameter-golf/data/tokenizers/fineweb_1024_bpe.model \
VOCAB_SIZE=1024 \
ITERATIONS=60 \
WARMUP_STEPS=5 \
MAX_WALLCLOCK_SECONDS=0 \
VAL_LOSS_EVERY=30 \
TRAIN_LOG_EVERY=10 \
DIAG_HEAVY_EVERY=10 \
python3 train_gpt.py
```

### 1xH100 Longer Iteration Run

If you want the same evals but a more meaningful single-GPU run:

```bash
cd /workspace/parameter-golf-codex-evals-testing

RUN_ID=evals_single_h100_longer \
DATA_PATH=/workspace/parameter-golf/data/datasets/fineweb10B_sp1024 \
TOKENIZER_PATH=/workspace/parameter-golf/data/tokenizers/fineweb_1024_bpe.model \
VOCAB_SIZE=1024 \
ITERATIONS=500 \
WARMUP_STEPS=10 \
MAX_WALLCLOCK_SECONDS=0 \
VAL_LOSS_EVERY=100 \
TRAIN_LOG_EVERY=20 \
DIAG_HEAVY_EVERY=20 \
python3 train_gpt.py
```

### 8xH100 Style Run

Use this when the machine actually has 8 visible GPUs:

```bash
cd /workspace/parameter-golf-codex-evals-testing

RUN_ID=evals_8xh100 \
DATA_PATH=/workspace/parameter-golf/data/datasets/fineweb10B_sp1024 \
TOKENIZER_PATH=/workspace/parameter-golf/data/tokenizers/fineweb_1024_bpe.model \
VOCAB_SIZE=1024 \
VAL_LOSS_EVERY=1000 \
TRAIN_LOG_EVERY=200 \
DIAG_HEAVY_EVERY=200 \
torchrun --standalone --nproc_per_node=8 train_gpt.py
```

## Live Eval Viewing

The raw training script still writes `logs/<RUN_ID>.txt`.

The clean view is:

```bash
cd /workspace/parameter-golf-codex-evals-testing
python3 training_diagnostics.py logs/<RUN_ID>.txt --follow
```

In some non-interactive SSH setups, `--follow` may buffer awkwardly. In that
case, prefer rerunning the one-shot summary repeatedly:

```bash
cd /workspace/parameter-golf-codex-evals-testing
python3 training_diagnostics.py logs/<RUN_ID>.txt
```

If `watch` is available, this is convenient:

```bash
watch -n 5 "python3 training_diagnostics.py logs/<RUN_ID>.txt"
```

## After-Run Summary

After training finishes:

```bash
cd /workspace/parameter-golf-codex-evals-testing
python3 training_diagnostics.py logs/<RUN_ID>.txt
```

To save a clean summary and copy the raw train log to persistent scratch space:

```bash
cd /workspace/parameter-golf-codex-evals-testing

python3 training_diagnostics.py logs/<RUN_ID>.txt > /workspace/run_logs/<RUN_ID>.summary.txt
cp logs/<RUN_ID>.txt /workspace/run_logs/<RUN_ID>.train.log
```

## Useful Environment Knobs

These are the eval-specific knobs added in `train_gpt.py`:

- `DIAG_EVAL_TOKENS`
  - size of the subset used for extra diagnostic evals
  - default: `1_048_576`
- `DIAG_EVAL_BATCH_SEQS`
  - batch size for the subset diagnostic eval
  - default: `16`
- `DIAG_HEAVY_EVERY`
  - cadence for gradient/parameter health stats
  - default: `200`

Existing cadence knobs that interact with this:

- `VAL_LOSS_EVERY`
- `TRAIN_LOG_EVERY`
- `ITERATIONS`
- `WARMUP_STEPS`

## How To Read The Signals

- `healthy`
  - nothing obviously broken at that checkpoint
- `learning_fast`
  - train loss is still dropping strongly
- `plateau_risk`
  - train-loss slope is flattening
- `noisy`
  - short-window loss variance is still high
- `overconfident`
  - average max probability is outpacing realized accuracy
- `underconfident`
  - average max probability is below realized accuracy
- `rare_tokens_lag`
  - the tail is much worse than common tokens
- `context_helping`
  - later sequence positions are easier than earlier ones
- `context_regressing`
  - later sequence positions are slightly worse than earlier ones

## Known RunPod Issues

### PyTorch 2.4.1 Compatibility

The RunPod image used on 2026-03-19 had PyTorch `2.4.1+cu124`.

That required a compatibility fallback for:

```python
F.scaled_dot_product_attention(..., enable_gqa=...)
```

The current branch now handles both cases.

### Step-0 Validation Is Expensive On 1 GPU

The script still runs the full validation set at `step 0` whenever
`VAL_LOSS_EVERY > 0`.

On a single H100, that can take a noticeable amount of time before the first
clean parser output appears.

If you want faster startup and do not need mid-run full validation, set:

```bash
VAL_LOSS_EVERY=0
```

You will still get the final validation pass.

### The Parser May Appear Empty Early

If the log only has header lines and no `step:` lines yet, the parser will show
an almost-empty summary. That just means the run has not reached the first train
or validation checkpoint line yet.

### Quantization Regression Is Separate

In the 2026-03-19 smoke run, the pre-quantization final validation was much
better than the post-quantization roundtrip validation:

- `step 60 val_bpb`: `2.8374`
- `final_int8_zlib_roundtrip val_bpb`: `3.7728`

That is not an eval bug. It points at the export / quantization path and should
be investigated separately.

## Reference Smoke Run

Reference run used while validating this guide:

- Repo path:
  - `/workspace/parameter-golf-codex-evals-testing`
- Run ID:
  - `evals_smoke_1xh100_20260319c`
- Clean saved summary:
  - `/workspace/run_logs/evals_smoke_1xh100_20260319c.summary.txt`
- Raw saved log:
  - `/workspace/run_logs/evals_smoke_1xh100_20260319c.train.log`

Important checkpoint values from that run:

- `step 0`
  - `val_bpb 4.1069`
  - `subset_bpb 4.1553`
  - `top1_acc 0.53%`
  - signals: `healthy`
- `step 30`
  - `val_bpb 3.0372`
  - `subset_bpb 3.0415`
  - `top1_acc 3.70%`
  - `rare_gap +1.8770`
  - signals: `rare_tokens_lag`, `overconfident`
- `step 60`
  - `val_bpb 2.8374`
  - `subset_bpb 2.8238`
  - `top1_acc 8.74%`
  - `rare_gap +1.6953`
  - signals: `rare_tokens_lag`

## Minimal Workflow

If you only want the shortest version:

```bash
ssh root@<POD_IP> -p <PORT> -i ~/.ssh/id_ed25519_runpod

git clone --branch codex/evals_testing --single-branch \
  https://github.com/iscore101/parameter_golf.git \
  /workspace/parameter-golf-codex-evals-testing

cd /workspace/parameter-golf-codex-evals-testing

RUN_ID=evals_test \
DATA_PATH=/workspace/parameter-golf/data/datasets/fineweb10B_sp1024 \
TOKENIZER_PATH=/workspace/parameter-golf/data/tokenizers/fineweb_1024_bpe.model \
VOCAB_SIZE=1024 \
ITERATIONS=60 \
WARMUP_STEPS=5 \
MAX_WALLCLOCK_SECONDS=0 \
VAL_LOSS_EVERY=30 \
TRAIN_LOG_EVERY=10 \
DIAG_HEAVY_EVERY=10 \
python3 train_gpt.py

python3 training_diagnostics.py logs/evals_test.txt
```
