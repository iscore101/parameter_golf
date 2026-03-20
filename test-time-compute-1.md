# Test-Time Compute 1: KV-Cached Document TTT Eval

This branch is:

- base: `codex/test-time-compute-1`
- branch: `codex/test-time-compute-1-kv-cache`

It adds a KV-cached streaming evaluator for the document-scoped LoRA TTT path in `train_gpt.py`.

## What Changed

- Added a `k_delta` LoRA path alongside the existing `q_delta`, `v_delta`, `out_delta`, and `logit_delta`.
- Added a streaming forward path that keeps per-layer KV state across eval blocks.
- Added a KV-cached document evaluator that:
  - does one larger prefill
  - scores incrementally in `SCORE_BLOCK` chunks
  - updates the LoRA adapter after each scored block
  - refreshes the current block in cache after each adapter update
- Kept the old overlapping-window document evaluator as a fallback.

The new path is used automatically when all of these are positive:

- `PREFILL_LEN`
- `SCORE_BLOCK`
- `MAX_EVAL_SEQ_LEN`

If any of them are `<= 0`, the evaluator falls back to the old windowed implementation.

## Prereqs

- CUDA machine with PyTorch installed
- `sentencepiece`
- FineWeb dataset shards and tokenizer from the repo README

Useful paths from the default repo layout:

- dataset: `./data/datasets/fineweb10B_sp1024`
- tokenizer: `./data/tokenizers/fineweb_1024_bpe.model`

## Quick Checkout

If you already have the repo cloned:

```bash
cd /workspace/parameter-golf
git fetch iscore101 codex/test-time-compute-1-kv-cache
git checkout codex/test-time-compute-1-kv-cache
python3 -m py_compile train_gpt.py
```

Fresh clone:

```bash
cd /workspace
git clone https://github.com/iscore101/parameter_golf.git
cd parameter_golf
git checkout codex/test-time-compute-1-kv-cache
python3 -m py_compile train_gpt.py
```

## New Knobs

- `PREFILL_LEN`
  - size of the first cached eval chunk
  - default: `DOC_EVAL_SEQ_LEN`
- `SCORE_BLOCK`
  - incremental scored block size after prefill
  - default: `DOC_EVAL_STRIDE`
- `KV_DTYPE`
  - cache dtype: `bfloat16`, `float16`, or `float32`
  - default: `bfloat16`
- `MAX_EVAL_SEQ_LEN`
  - rolling cache length cap
  - default: `DOC_EVAL_SEQ_LEN`

The existing TTT knobs still matter:

- `DOC_EVAL_SEQ_LEN`
- `DOC_EVAL_STRIDE`
- `TTT_LORA_RANK`
- `TTT_LORA_ALPHA`
- `TTT_LORA_LAYERS`
- `TTT_LORA_LR`
- `TTT_STEPS_PER_STRIDE`
- `TTT_ADAPT_TOKENS`
- `TTT_STATE_MOMENTUM`

## Recommended Starting Point

Start here unless you already have a better sweep:

```bash
DOC_EVAL_SEQ_LEN=1024
DOC_EVAL_STRIDE=128
PREFILL_LEN=1024
SCORE_BLOCK=128
MAX_EVAL_SEQ_LEN=1024
KV_DTYPE=bfloat16
TTT_LORA_RANK=8
TTT_LORA_ALPHA=16
TTT_LORA_LAYERS=4
TTT_LORA_LR=0.02
TTT_STEPS_PER_STRIDE=1
TTT_ADAPT_TOKENS=128
TTT_STATE_MOMENTUM=0.8
```

Rule of thumb:

- keep `PREFILL_LEN == MAX_EVAL_SEQ_LEN` for the first run
- keep `SCORE_BLOCK == DOC_EVAL_STRIDE` for the first run
- use `KV_DTYPE=bfloat16` unless memory is extremely tight

## 1xGPU Smoke Run

This is the fastest way to confirm the branch works and that the KV-cached doc evaluator is active:

```bash
cd /workspace/parameter-golf

RUN_ID=kv_ttt_smoke \
DATA_PATH=/workspace/parameter-golf/data/datasets/fineweb10B_sp1024 \
TOKENIZER_PATH=/workspace/parameter-golf/data/tokenizers/fineweb_1024_bpe.model \
VOCAB_SIZE=1024 \
ITERATIONS=20 \
WARMUP_STEPS=2 \
MAX_WALLCLOCK_SECONDS=0 \
VAL_LOSS_EVERY=0 \
TRAIN_LOG_EVERY=5 \
DIAG_EVAL_TOKENS=0 \
DIAG_HEAVY_EVERY=0 \
DOC_EVAL_SEQ_LEN=1024 \
DOC_EVAL_STRIDE=128 \
PREFILL_LEN=1024 \
SCORE_BLOCK=128 \
MAX_EVAL_SEQ_LEN=1024 \
KV_DTYPE=bfloat16 \
TTT_LORA_RANK=8 \
TTT_LORA_ALPHA=16 \
TTT_LORA_LAYERS=4 \
TTT_LORA_LR=0.02 \
TTT_STEPS_PER_STRIDE=1 \
TTT_ADAPT_TOKENS=128 \
TTT_STATE_MOMENTUM=0.8 \
torchrun --standalone --nproc_per_node=1 train_gpt.py
```

## 8xH100-Style Run

Use this on a machine with 8 visible GPUs:

```bash
cd /workspace/parameter-golf

RUN_ID=kv_ttt_8xh100 \
DATA_PATH=/workspace/parameter-golf/data/datasets/fineweb10B_sp1024 \
TOKENIZER_PATH=/workspace/parameter-golf/data/tokenizers/fineweb_1024_bpe.model \
VOCAB_SIZE=1024 \
VAL_LOSS_EVERY=1000 \
TRAIN_LOG_EVERY=200 \
DIAG_HEAVY_EVERY=200 \
DOC_EVAL_SEQ_LEN=1024 \
DOC_EVAL_STRIDE=128 \
PREFILL_LEN=1024 \
SCORE_BLOCK=128 \
MAX_EVAL_SEQ_LEN=1024 \
KV_DTYPE=bfloat16 \
TTT_LORA_RANK=8 \
TTT_LORA_ALPHA=16 \
TTT_LORA_LAYERS=4 \
TTT_LORA_LR=0.02 \
TTT_STEPS_PER_STRIDE=1 \
TTT_ADAPT_TOKENS=128 \
TTT_STATE_MOMENTUM=0.8 \
torchrun --standalone --nproc_per_node=8 train_gpt.py
```

## How To Verify The KV Path Is Active

You should see log lines like:

```text
doc_eval:docs:... stride:128 seq_len:1024 ... prefill_len:1024 score_block:128 kv_dtype:bfloat16 max_eval_seq_len:1024
doc_ttt_eval_mode:kv_cached prefill_len:1024 score_block:128 max_eval_seq_len:1024 kv_dtype:bfloat16
final_int8_doc_ttt_lora val_loss:... val_bpb:... eval_time:...ms
```

If you want to force the old evaluator for comparison:

```bash
PREFILL_LEN=0
```

or:

```bash
SCORE_BLOCK=0
```

or:

```bash
MAX_EVAL_SEQ_LEN=0
```

## Practical Tuning Notes

- Bigger `PREFILL_LEN` reduces repeated work but uses more memory.
- Smaller `SCORE_BLOCK` gives more frequent TTT updates but more forward passes.
- Bigger `MAX_EVAL_SEQ_LEN` keeps more context in cache, but increases memory and attention cost.
- `KV_DTYPE=float16` may be worth trying if you need a smaller cache footprint.
- The cache stores per-layer K/V state for the streamed eval path, so long documents benefit the most.

## Minimal Sanity Checks

Before launching a real run:

```bash
python3 -m py_compile train_gpt.py
git rev-parse --short HEAD
```

After a run:

```bash
python3 training_diagnostics.py logs/<RUN_ID>.txt
rg -n "doc_ttt_eval_mode|final_int8_doc_ttt_lora" logs/<RUN_ID>.txt
```
