# transformer v0.0003 — Dyck-2 balanced classification and 2-digit arithmetic

## Implementation
- `src/neural/tasks_v3.l`:
  1. **Dyck-2 balanced-bracket classification**, length 6 (3 pairs), symbols
     0=`(`, 1=`)`, 2=`[`, 3=`]`. All 40 Dyck-2 balanced words are generated
     recursively; 40 near-miss invalid words are made by flipping the first
     closing bracket type. Sequence is `[BOS, brackets(6), ANS]` (V=8:
     BOS=4, ANS=5, VALID=6, INVALID=7). Loss mask is 1 only at the ANS position;
     dataset 80 total, held-out indices multiple of 8 -> 10 examples (5 valid,
     5 invalid). Training order alternates valid/invalid to avoid class-order
     collapse.
  2. **2-digit + 2-digit arithmetic**, operands 10..17 (64 pairs), sequence
     `[BOS, a_t, a_u, PLUS, b_t, b_u, EQ, r_t, r_u]` (V=14: digits0..9,
     PLUS=10, EQ=11, BOS=12, EOS=13). Loss mask is 1 at positions 6..8
     (EQ->r_t, r_t->r_u, r_u->EOS). Held-out indices multiple of 8 -> 8 pairs.
- Data gates (`tests/test_v3_data.l`) independently verify all 40 valid words
  pass and all 40 near-miss words fail a stack checker, and all 64 arithmetic
  token rows equal the true sums.

## Initial measurements (CPU Q16, D8 H2 DH4 FF16 L1 maxseq16, Adam lr 0.01)
Both trained 3,500 single-example Adam steps, seed 12345:
- Dyck-2 held-out: (5/10 correct; valid 0/5, invalid 5/5), masked loss Q16
  **45,491** (~0.694 ≈ ln 2). Model collapsed to predicting INVALID; training
  loss stayed near ln 2 through 3,500 steps. Single-pair overfit probe reaches
  loss ~230/260 in 400 steps, so optimization/backprop can memorize examples
  but did not learn discriminating features at this capacity/lr/budget.
- Arithmetic held-out: exact **0/8**, token **8/24**, loss Q16 **116,414**
  (~1.78). Loss dropped to ~53,686 at step 2500 then spiked to 111,221 (step
  3000) and 125,013 (step 3500), indicating Q16 Adam instability at lr 0.01.
  Earlier 800-step probe had loss 183,240 -> ~61-69k and token 17/24, showing
  some partial learning before the late destabilization.
- Checkpoint save/load reproduces held-out numbers exactly for both tasks.

## Assessment
These are negative/partial results, not claimed successes. Both tasks and data
are implemented and gated, but the tiny 1-layer D8 model at fixed lr 0.01 does
not solve either task in 3,500 CPU steps. Next work: lr decay/gradient clipping,
simpler Dyck variant or deeper model, and full v0.0003 training-reproduction
gate once training is stable.

## Gates
`cd /research/transformer_v0.0003 && bash verify.sh` ->
`VT0003-TRANSFORMER-ALL-PASS`:
inherited v0.0002 gates plus `G-TF-V3-DATA` and `G-TF-V3-EVAL`.

## Iteration 5 — optimizer stabilization and tuning results
Changes:
- `tf-adam-arr!` now clamps the Q16 Adam update ratio mhat/sqrt(vhat) to
  +/-4.0 (Q16 262144). Before this, D8 L2 Dyck training overflowed to loss
  ~1e11 and arithmetic lr 0.01 destabilized late. With clipping, D8 L2 stayed
  finite; arithmetic at lr 0.003 is stable.
- Arithmetic held-out split changed from index%8==0 (which aliased all held-out
  pairs to b=10) to 8 varied pairs across the 10..17 x 10..17 grid:
  indices {1,8,23,28,34,46,51,61}; training uses the other 56 pairs in explicit
  deterministic order. Loss uses lr=0.003 clipped Adam, 3,500 steps.
- Added Dyck-2 next-token language modeling task (`dkl-*`): input
  `[BOS, 6 brackets]`, targets `[6 brackets, EOS]`, dense mask on all 7
  positions; 40 valid Dyck-2 words split 35 train / 5 held-out.

Measured results (D8 H2 DH4 FF16 L1 maxseq16, seed 12345):
- **Arithmetic** (lr 0.003 clipped, 3500 steps): train-step loss Q16
  182,954 -> 18,818; held-out exact **5/8**, token **21/24**, loss Q16
  **42,044**. Checkpoint `arith_l2.model` (7,624B) reload exact.
- **Dyck-2 next-token LM** (lr 0.003 clipped, 2500 steps): train-step loss Q16
  137,089 -> 36,526; held-out exact 0/5 (continuations are ambiguous),
  token **23/35** (65.7%), loss Q16 **38,054**. Checkpoint `dyck_lm_l6.model`
  (6,856B) reload exact. This shows measurable grammar/local-structure
  learning even though exact full-word continuation is not achieved.
- Legacy Dyck-2 classification remains negative: held-out (5/10 correct;
  valid 0/5, invalid 5/5), loss 45,491 (~ln2). Additional tuning experiments
  (lr 0.003/0.005, D8 L1/L2, D16 L1, 2500-5000 steps) all stayed at ln2 on
  the full 70-example training set. A 14-example subset (7 valid words + their
  own near-miss invalid partners) overfits to 14/14 (loss 173) in 1500 steps
  and transfers 6/10 on the full held-out set, indicating some feature
  learning is possible but not enough to fit the full 70-example set in the
  CPU budget. Dyck-1 length-8 classification also stayed at ln2 (2500 steps).

Verification:
- `cd /research/transformer_v0.0003 && bash verify.sh` ->
  `VT0003-TRANSFORMER-ALL-PASS` (~22s); updated `G-TF-V3-DATA` and
  `G-TF-V3-EVAL` include legacy classification, Dyck LM, and arithmetic.
- `bash verify_train_v3.sh` -> `G-TF-V3-TRAIN PASS` (~3m41s wall parallel;
  Dyck LM 2m10s, arithmetic 3m41s; reload exact).
- `verify_all.sh` runs verify.sh, verify_controls.sh, verify_train.sh,
  verify_train_v3.sh.

## Iteration 6 addition — length/depth scan and sequence scaling
- Length scan (matched budget: 56 train / 8 held-out, D8 H2 DH4 FF16 L1
  maxseq16, 3500 clipped-Adam lr0.003 steps):
  `tests/train_copy_l4_subset.l` Copy length 4:
  init `((0 8 5 40) 131155)` -> final `((8 8 40 40) 1175)` (exact 8/8,
  token 40/40, loss Q16 1175).
- Depth scan: `tests/train_copy_l2.l` Copy length 3 with 2 layers (D8 L2):
  init `((0 3 32) 129732)` -> final `((0 8 32) 108933)` after 3500 steps
  (held-out exact 0/8, token 8/32); log shows plateau
  `((500 76799) (1000 82718) (1500 104279) (2000 106182) (2500 106401)
  (3000 105455) (3500 105009))`. Negative depth result at this lr/init; deeper
  model needs separate tuning (no divergence after ratio clamp).
- OOD length eval from length-3 checkpoints already recorded: exact 0/32 copy,
  0/46 reverse on length 4.
- Sequence scaling (`tools/measure_seq_scale.py`, D8 L1, maxseq=seq):
  `SEQ-SCALE base_ms=184.4 fwd8=21.71 step8=66.45 fwd16=36.60 step16=114.73
  fwd32=91.34 step32=251.26 fwd64=259.90 step64=622.06` (best-of-1/2 observed
  timings; run-dependent). At seq64, one train step ~0.62s; character-level
  text (seq128+, larger width) is deferred until native Q16 tensor kernels
  are implemented. This is a measured resource boundary, not a correctness
  failure.
- Analysis note: `docs/analysis-dlm-vs-transformer.md` compares transformer
  attention/FFN/residual/weights with DLM kernel admission/warrant/retraction/
  packed cells, citing dlm_v0.0560 file lines and gate evidence.

## Final verification note
- With v0.0003 clipped Adam, the shuffled-target control (`verify_controls.sh`,
  800 steps) gives held-out exact 0/8, token 10/32, loss Q16 73,209; the
  v0.0002 unclipped control remains exact 0/8, token 19/32, loss 93,849.
- Final external verification passed: `bash /research/transformer_verify_all.sh`
  -> `TRANSFORMER-ALL-VERSIONS-PASS` (9m02s wall), covering v0.0001 verify,
  v0.0002 verify_all (fast gates + controls + full Copy/Reverse retrain), and
  v0.0003 verify + controls + full Dyck-2 LM/arithmetic retrain.
