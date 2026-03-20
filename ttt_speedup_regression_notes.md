# TTT Speedup Regression Notes

## Goal

Speed up document-scoped TTT evaluation enough to finish a full 50,000-document validation pass within 80 minutes on 1x H100.

## Speedup Changes In This Branch

- Added absolute-position tracking to the KV cache via `AttentionKVCache.next_pos`.
- Switched cached streaming attention to append already-rotated keys instead of re-rotating cached keys every chunk.
- Batched documents that never trigger a TTT optimizer step through a plain forward path.
- Used fused Adam for the TTT optimizer when available on CUDA.
- Refreshed cache state with `forward_features_stream(...)` after an update instead of recomputing logits.

## What Worked

- Runtime target was met on the patched path with:
  - `prefill_len=1024`
  - `score_block=352`
  - `max_eval_seq_len=1024`
- Full run time on the trained checkpoint was about `68m59s`.

## What Went Wrong

- The speedup branch hurt metric quality badly.
- Full run result on the patched path:
  - baseline `val_bpb=1.2318`
  - patched TTT `val_bpb=1.9307`
  - delta `+0.6989` worse

The key question was whether the quality drop came only from using a larger `score_block`, or whether the speedup code itself changed behavior.

Smaller-scale matched tests showed the speedup code changed behavior even at the original `score_block=128`.

### Long-doc subset (`80` docs, `211,303` predicted tokens)

- Pre-speedup, no TTT: `val_bpb=2.0448`
- Pre-speedup, TTT (`score_block=128`): `val_bpb=1.8824`
- Patched, no TTT: `val_bpb=2.1871`
- Patched, TTT (`score_block=128`): `val_bpb=2.0424`

### Mixed subset (`128` random docs, `174,554` predicted tokens)

- Pre-speedup, no TTT: `val_bpb=1.9052`
- Pre-speedup, TTT (`score_block=128`): `val_bpb=1.8013`
- Patched, no TTT: `val_bpb=1.9924`
- Patched, TTT (`score_block=128`): `val_bpb=1.8958`

## Interpretation

- Pre-speedup TTT was helping on matched smaller-scale tests.
- The patched branch still showed some improvement relative to its own shifted baseline, but its absolute metrics were worse.
- That means the regression is not explained only by the faster `score_block=352` setting.
- The most likely culprit is the KV-cache / rotary-position rewrite, because the regression already appears on the long-doc subset where short-document batching does not apply.

## Likely Next Step

Recover metric parity with the pre-speedup `score_block=128` path first, then reintroduce runtime optimizations one at a time.

## Related Artifacts

- Local benchmark record:
  - `/Users/anthonywong/Desktop/parameter_golf_clean/default_model_storage/default_model_ttc1_20260320_80min_1xh100/results/ttt_efficiency_benchmarks_20260320.json`
- Local pre/post comparison:
  - `/Users/anthonywong/Desktop/parameter_golf_clean/default_model_storage/default_model_ttc1_20260320_80min_1xh100/results/ttt_smallscale_compare_pre_post_speedups_20260320.json`
- Local full patched run:
  - `/Users/anthonywong/Desktop/parameter_golf_clean/default_model_storage/default_model_ttc1_20260320_80min_1xh100/results/ttt_kv_cache_speedup_v1_sb352_full.json`
