# transformer v0.0002 — Q16 backward, Adam, Copy/Reverse training, checkpoints

## Implementation
- `src/neural/model.l`: `tf-forward-cache` storing per-layer/per-head
  attention matrices plus activations (fixes v0.0001's last-head-only storage).
- `src/neural/backward.l`: manual Q16 reverse-mode autodiff through CE,
  LM head, final LayerNorm, multi-head causal attention/softmax, QKV projections,
  residual/output projection, ReLU FFN, LayerNorm, embeddings; masked CE support;
  SGD and Adam optimizer (Q16 moments, gradient scale 256 for second-moment
  resolution).
- `src/neural/tasks.l`: fixed-length Copy/Reverse decoder-only task.
  Vocabulary: symbols 0..3, BOS=4, EOS=5, SEP=6 (V=7). Sequence layout
  `[BOS, source(L), SEP, target-body(L)]`, N=2L+2; loss mask is 1 only at the
  L+1 target positions (SEP through last target body token). Target at last
  position is EOS.
- `src/neural/checkpoint.l`: binary i64 model save/load with 7-word metadata
  and FNV-1a checksum/atomic rename via Maru v0.0002 `checkpoint-save/load`.
  Copy/reverse length-3 checkpoints are 6,728 bytes each.

## Defect correction during v0.0002
The first task layout `[BOS, source] -> [source, EOS]` was causally impossible
for a decoder-only model at position 0: the first target symbol is not yet in
the causal context. That version plateaued around loss 0.9 (Q16 ~60k) and was
discarded. The corrected `[BOS, source, SEP, target-body]` layout with masked
output loss is learnable and matches autoregressive generation from the prompt.

## Training results (CPU Maru Q16, D8 H2 DH4 FF16 L1 maxseq16, Adam lr 0.01)
Both tasks trained 3,500 single-example Adam steps, seed 12345, deterministic:
- Copy length 3: train loss Q16 125,662 -> 170; held-out loss 154; held-out
  exact-match 8/8, token accuracy 32/32.
- Reverse length 3: train loss Q16 129,938 -> 2,737; held-out loss 225;
  held-out exact-match 8/8, token accuracy 32/32.
- Checkpoint reload reproduces held-out evaluation exactly.
- Observed wall time: 2m47s for Copy in one run; concurrent Copy+Reverse run
  3m10s wall (16-core host, each process ~3m8s CPU).
- Q16 finite-difference gradcheck max error 392 Q16 (tolerance 1024).
- Determinism check: two identical 20-step Adam runs yield identical logits
  (`TD-SAME true`, `TD-LOSS20 94450`).

## Gates
`cd /research/transformer_v0.0002 && bash verify.sh` -> `VT0002-TRANSFORMER-ALL-PASS`:
`G-TF-TENSOR`, `G-TF-FORWARD`, `G-TF-GRAD`, `G-TF-PREV-TOKEN`,
`G-TF-CHECKPOINT`, `G-TF-TRAIN-DET`, `G-TF-EVAL`, `G-TF-CPU`.
Full retraining: `bash verify_train.sh` ->
`G-TF-TRAIN-PASS`; `bash verify_all.sh` runs both and prints
`VT0002-ALL-SUITES-PASS`.

## Notes / limits
- Q16 Adam can transiently destabilize (reverse curve spiked then converged) and
  fixed-point overflow is possible at higher lr/diverged runs; gradient clipping
  or lr schedule is future work.
- This is still a tiny model/task; sequence-length OOD and mechanism ablations
  are next.

## Iteration 3 addition — mechanism controls and ablations (measured)
All ablation numbers are held-out length-3 (8 sequences, 32 target tokens) using the
saved checkpoints; loss is Q16 mean CE.

| Condition | Copy (exact, tokens, loss) | Reverse (exact, tokens, loss) |
|---|---|---|
| baseline | (8, 32, 154) | (8, 32, 225) |
| position embedding zeroed | (0, 4, 2604917) | (0, 5, 813068) |
| head0 V rows zeroed | (0, 13, 303984) | (2, 24, 39561) |
| head1 V rows zeroed | (2, 26, 130126) | (0, 8, 371734) |
| both heads zeroed | (0, 10, 759091) | (0, 14, 256236) |
| length-4 OOD (trained L3) | (0, 32, 2387159) | (0, 46, 938887) |
| cross-task targets | (2, 20, 316140) | (2, 20, 221564) |

- Position embedding is required for both tasks.
- Head knockout shows non-redundant heads; head1 contributes more in these two
  length-3 checkpoints, head0 retains partial contribution (copy/reverse differ).
- Attention row dump for held-out index 24 (digits 0,2,1): Copy head0 attends
  source positions matching the first two target predictions (weights 65452 at
  pos1, 63191 at pos2), while copy third prediction is carried by head1 (65410 at
  pos3). Reverse head1 attends expected reversed source positions (65452 pos3,
  62083 pos2, 65410 pos1). This is direct evidence of positional content routing,
  not just loss drop.
- Length-3 checkpoints do not extrapolate to length 4 (exact 0), so length
  generalization requires separate training/architecture study.
- Cross-task evaluation gives 2/8 exact (consistent with palindromic examples);
  full performance requires matching targets.
- Shuffled-target control (`verify_controls.sh`, 800 Adam steps): train loss
  136,477 -> 44,407 but held-out exact 0/8, token 19/32, loss 93,849; the model
  memorizes training associations and fails held-out generalization.
- CPU timing (`tools/measure_train_time.py`): D8 H2 DH4 FF16 L1 maxseq16 seq8
  Copy length3 Adam training step ~48.0 ms/step (best of 2, baseline subtracted;
  single run observed, varies ~42-48ms across runs). Forward: tiny ~5.2ms,
  medium ~64ms.
- Gates added: `G-TF-ABLATE`, `G-TF-TRAIN-TIMING` in `verify.sh`;
  `G-TF-SHUFFLED-CONTROL` in `verify_controls.sh`; `verify_all.sh` runs all.
