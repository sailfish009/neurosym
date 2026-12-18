# transformer v0.0004 — maru_v0.0003 i64 memory-block kernel port

## Port
- `src/neural/tensor.l`: Q16 tensors are now wrappers `(tf-buf <memory-block> len)`
  over maru_v0.0003 opaque i64 elements. The wrapper carries length because
  maru_v0.0003 `memory-block/length` returns stored `size` (currently 0 from the
  constructor); this is recorded as a Maru primitive bug to fix later.
- C kernels wired: `mb-q16-matvec`, `mb-q16-linear-bwd`, `mb-q16-softmax`,
  `mb-q16-layernorm`, `mb-q16-adam-step!`. `tf-slice/tf-copy/tf-copy-into!` use
  `mb-copy-range` byte copies. Scalar attention / LayerNorm-backward loops remain
  Lisp over `tf-ref/tf-set!` (memory-block load/store), a known remaining bottleneck.
- `src/neural/model.l`, `backward.l`, `tasks*.l`, `checkpoint.l`, tests:
  converted tensor access to `tf-ref/tf-set!/tf-len`; arrays no longer used.
- `*tf-use-bias*` default 0 preserves v0.0003 semantics for parity: v0.0003
  `tf-matvec` checked `(pair? bias)`, which is false for `<array>` (Maru pair?
  on array is `()`), so biases were never added in the baseline. Setting
  `*tf-use-bias*` to 1 enables bias in v4 for a later variant arm.

## Parity (observed)
- `G-TF-TENSOR`: T-MUL/T-DIV/T-EXP0/T-SQRT/T-SOFT/T-LN/T-MV exact.
- `G-TF-FORWARD`: TF-SHAPE/ARGMAX/ATT-SUM/MASK/DET/CAUSAL/LOG-PREFIX exact.
- `G-TF-GRAD`: `GD-LOSS 93424`, finite-diff max 392 Q16, same as v0.0003.
- `G-TF-TRAIN-DET`: `TD-LOSS20 94450`, `TD-SAME true` exact.
- `G-TF-EVAL`: saved Copy/Reverse checkpoints held-out 8/8 exact, 32/32 tokens;
  loss Q16 154/225 exact.
- `G-TF-ABLATE`, `G-TF-V3-DATA`, `G-TF-V3-EVAL` exact (Dyck LM 23/35 loss38054;
  arithmetic exact5/8 token21/24 loss42044).
- `bash verify.sh` -> `MN0006-TRANSFORMER-ALL-PASS` (~17s).

## Speed (observed, startup-subtracted, single best-of-N)
- Forward CPU: tiny 2.064 ms vs v0.0003 5.4 ms smoke (≈2.6x); medium 20.35 ms
  vs 64 ms (≈3.1x).
- Training step (D8 H2 DH4 FF16 L1 maxseq16 seq8 Adam): **20.75 ms** vs v0.0003
  ~47.6 ms (≈2.3x).
- Sequence scaling v4: fwd8 21.88, step8 47.31; fwd16 33.15, step16 101.71;
  fwd32 66.21, step32 201.94; fwd64 201.48, step64 579.91 ms. seq64 is dominated
  by scalar attention/LN-bwd over memory-block loads; a C attention/LN-backward
  kernel is the next Maru optimization if large-seq sweeps block.

## Next
- 6-axis variant sweep in v0.0004 (attention top-k/STE, position relative/content-key,
  FFN width-0/sparse KV memory, sign/DFA credit, looped T=2/3, norm/quantization);
  each variant logged in a registry, then transfer positive hints to dlm_v0.0562.

## Variant batch 1 (Copy len3 train 3000 steps, lr Q16 655, seed 12345)
Script: `tools/variant_sweep.py --steps 3000 --lr 655 --doc docs/variants-0004-batch1.md`
Run: 10 variants in parallel on 16-core host; wall ~5m15s total, per-variant ~190-315s
under parallel load. Raw logs under `out/variants/`; table in
`docs/variants-0004-batch1.md`.

| variant | L3 held-out (exact/total, token, loss) | L4 OOD eval |
|---|---|---|
| baseline | (8/8, 32/32, 200) | (0/32, 44/160, 849984) |
| att_top1 (masked top-1) | (0/8, 18/32, 85877) | (0/32, 26/160, 860425) |
| att_top2 (masked top-2) | (0/8, 8/32, 109345) | (0/32, 32/160, 109384) |
| pos_none | (0/8, 10/32, 73656) | (0/32, 32/160, 349134) |
| pos_rel (static recency bias) | (0/8, 8/32, 109277) | (0/32, 32/160, 110877) |
| ffn_width0 | (0/8, 8/32, 109288) | (0/32, 32/160, 109589) |
| bias_on (*tf-use-bias*=1) | (3/8, 26/32, 23560) | (0/32, 48/160, 612434) |
| sign_step (lr655, th0) | (0/8, 8/32, 168452) | (0/32, 8/160, 1121561) |
| loop_t2 (tied 1 layer x2) | (8/8, 32/32, 467) | (0/32, 34/160, 630787) |
| loop_t3 (tied 1 layer x3) | (5/8, 29/32, 34780) | (0/32, 36/160, 309344) |

Observed: baseline remains strongest (best loss/L4 token); bias_on learns partially
(3/8 exact) showing the v3 ignored-bias quirk was real; masked top-1 learns partial
routing (18/32 token) while top-2 still dead within budget; width-0 FFN, static
relative bias, pos_none and sign-step fail/undertrain in this budget; looped T2
matches L3 exact but has worse OOD/L4 than baseline and costs T forward/backward
passes; loop_t3 undertrains. No variant met the predeclared transfer condition
(equal/better held-out or OOD + lower active resource + shuffled-label collapse)
at this budget; next batch should tune per-variant lr/steps and add STE/DFA/local
loss explicitly before drawing mechanism conclusions.

## Variant batch 2 (divergence isolation + STE/sparse/sign-EMA)
Script `tools/variant_sweep2.py --steps 3000 --th 64 --doc docs/variants-0004-batch2.md`
(periodic eval every 500 steps recorded in doc; raw logs `out/variants2/`).

| variant | schedule/lr | L3 final | L4 final token/160 | best periodic L3 loss |
|---|---|---|---|---|
| loop_t2_decay | 655/328/164 per 1k | (8/8, 32/32, 124) | 52 | 124 @3000 |
| loop_t3_decay | 655/328/164 | (8/8, 32/32, 235) | 56 | 235 @3000 |
| bias_on_decay | 655/328/164 | (8/8, 32/32, 159) | 38 | 159 @3000 |
| att_top2_decay | 655/328/164 | (0/8, 8/32, 109699) | 32 | 75780 @500 |
| loop_t2_eps4096 | eps 4096, lr655 | (0/8, 16/32, 55414) | 24 | 50727 @1500 |
| att_ste_top1 | dense-surrogate STE | (8/8, 32/32, 180) | 41 | 138 @2000 (late spike 4998, recover 180) |
| ffn_top2 | top-2 sparse FFN | (8/8, 32/32, 1094) | 39 | 139 @1500 (spike @2500, recover) |
| sign_ema | EMA beta0.9 lr128 th64 | (8/8, 32/32, 132) | 29 | 125 @1000 |

Findings:
- Lowering lr via step decay fixes late divergence: `loop_t2_decay` holds final
  L3 exact 8/8 loss 124 and improves L4 token 44→52 over baseline; `loop_t3_decay`
  reaches 8/8 loss235 and L4 token56; `bias_on_decay` reaches 8/8 loss159.
- Large Adam eps floor 4096 alone prevents divergence but stalls convergence
  (token 16/32, loss 55414): eps is a blunt stability fix; step-decay is superior.
- `att_ste_top1` (hard top-1 forward + dense-softmax backward surrogate) learns
  8/8 exact loss180, confirming the zero Wq/Wk gradient of masked top-1 was a
  surrogate issue; it still oscillates late without decay (best loss138 @2000).
- `ffn_top2` sparse KV-memory FFN learns 8/8 exact (loss1094; best139 @1500)
  with oscillation late; needs decay/EMA schedule next.
- EMA sign_step (lr128, threshold64) learns 8/8 exact loss132 vs failed raw
  sign_step; periodic oscillation suggests lower lr/schedule tuning.
- `att_top2_decay` still fails within budget (masked top-2 zero-gradient/plateau).
- Periodic curves and train-500 averages are in `docs/variants-0004-batch2.md`.
- Batch1 tool loop+sign gradient-sum ordering bug fixed in `tools/variant_sweep.py`;
  batch2 already computed `gview` before optimizer selection.

Deferred for next batch: head-wise learnable relative offsets/content-key attention,
DFA/local-loss credit, sparse top-m with lr decay, and multi-task/multi-seed +
shuffled-label confirmation of leading variants (loop_t2_decay, loop_t3_decay,
bias_on_decay, att_ste_top1, sign_ema) before any dlm_v0.0562 transfer.

## STE dV fix + Batch 3 (multi-task/seed leading variants)
- `model.l` layer cache now keeps both `att-h` (actual forward routing; hard for
  STE) and `probs-h` (dense surrogate); `backward.l` uses `att-h` for dV and
  `probs-h` only for the dense softmax surrogate in dQ/dK. Baseline parity
  re-verified (`MN0006-TRANSFORMER-ALL-PASS`).
- `tools/variant_sweep2.py` now includes `baseline_decay` and appends every
  result to `out/variant_registry.jsonl`.
- `tools/variant_batch3.py`: leading decayed variants x Copy/Reverse x seeds
  {12345, 777}, 2000 steps (decay 655→328→164; sign EMA 128→64→32), results in
  `docs/variants-0004-batch3.md` and JSONL registry.

Observed (2000 steps; L3 held-out exact/token/loss -> loss; L4 token/160):
- baseline_decay: copy s12345 8/8 loss141 L4 33; copy s777 4/8 loss7861 L4 41;
  reverse s12345 8/8 loss129 L4 42; reverse s777 0/8 loss56406 L4 41.
- loop_t2_decay: copy s12345 8/8 loss154 L4 39; copy s777 8/8 loss887 L4 49;
  reverse both seeds fail (0/8, L4 32/16).
- att_ste_decay (dV-fixed): copy both seeds fail (0/8, token12/10); reverse
  s12345 8/8 loss183 L4 24; reverse s777 fails (0/8).
- ffn_top2_decay: copy both seeds 8/8 (loss137/135, L4 34/43); reverse both
  seeds fail (0/8).
- sign_ema_decay: copy both seeds 8/8 (loss268/124, L4 16/42); reverse both
  seeds fail (0/8).
- High task/seed variance: no variant meets the transfer condition yet; the
  leading hints are task-specialized (loop/ffn/sign copy; STE reverse). Need
  Arithmetic/Dyck-2, third seed, and shuffled-label controls before any DLM
  transfer claim.

## Mechanism prototype (relative/content-key routing) — first probe
Added flags:
- `*tf-att-score-mode* 1`: content-key score `-q16_mul(Σ|q_i-k_i|, inv)` with
  L1-sign backward; `*tf-att-rel-learn* 1`: per-head learnable relative bias
  table (`tf-relbias-init/zero-grad/sgd!`), used with absolute position disabled.
- Also fixed an introduced MAXSEQ bug in backward (global maxseq had replaced
  model maxseq in dpos allocation; caused OOB at seq>16) and fixed Maru
  `memory-block` constructor to record byte capacity (`G-MEMBLOCK-LEN`), allowing
  v4 tensors to be raw memory-blocks and restoring seq64 stability. `verify.sh`
  -> `MN0006-TRANSFORMER-ALL-PASS`.
- Probe Copy L3 2000 steps decay, seed12345:
  - content-key (pos_none + score-mode1): L3 `(0 8, 13/32, 93398)`, L4 token41/160
  - learnable per-head relative bias (pos_none + rel-learn1): L3 `(0/8, 15/32, 65598)`,
    L4 token46/160; learned bias entries nonzero per head (e.g. 386..1955), but
    neither solves L3 within 2000 steps. This is an early negative/partial signal;
    needs longer training, multi-seed, and attention-alignment probes before DLM
    transfer.
