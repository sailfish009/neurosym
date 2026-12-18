# neurosym_v0.0007 — rename from maru_neural + v7 optimizer/loop training

## Rename / version bump
- Tree: `/research/maru_neural_v0.0006` -> `/research/neurosym_v0.0007`
  (previous tree preserved).
- Internal source directory: `src/neural/` -> `src/neurosym/`; channel.lst,
  tools, README paths updated.
- Gate markers: `NS0007-TRANSFORMER-ALL-PASS` / `NS0007-ALL-SUITES-PASS`.
- Maru runtime dependency: `/research/maru_v0.0005` (adaptive Q16 Adam from
  previous step; kernel extended with optional AdamW decoupled weight decay
  parameter `wd`, tested by G-Q16-ADAM-HI with wd=0; self-host gen 2).

## v7 training additions (`src/neurosym/ldt_task.l`)
- `ldt-cos-pi`: Q16 8-term Taylor cosine on [0,1].
- `ldt-lr-cos`: 10% linear warmup then cosine decay to 5% of lr0.
- `ldt-train-v7`: uses averaged reported loss (`*lat-loop-avg* 1`) with
  unscaled backward gradients (`*lat-bwd-no-avg* 1`), adaptive Maru Adam
  (`*lat-adam-hi* 1`, gmax 2.5M), AdamW weight decay `*lat-wd*` (Q16 6554 =
  0.1).
- `tests/run_ldt_arm_v7.l`, `tools/run_ldt_sweep_v7.py`; prereg
  `docs/prereg-0007-ldt-v7.md` (SHA-256 in `out/`).

## v7 held-out result (16 train, 2000 steps, lr0=164 Q16, T={1,2,4,8})
Tuple `(valid, deduced, unsound, puzzles_unsound, solved, blank_exact,
conf_tp, conf_fn)`:
- T1: `(32, 859, 198, 32, 0, 56, 0, 8)` — no collapse
- T2: `(32, 833, 162, 32, 0, 88, 0, 8)` — best; unsound 162/833=19.4%,
  blank 88/256, wrong_elim .874, sol_keep .367
- T4: `(32, 834, 188, 32, 0, 67, 0, 8)` — no collapse
- T8: `(32, 1024, 256, 32, 0, 0, 0, 8)` — collapse persists at T=8 (lr too
  high for 8-loop unroll even with warmup/cosine/wd)
- D2 shuffled T8: collapse (same tuple)
- T_eval=16 descriptive: T1 blank44, T2 blank108, T4 blank89, T8 0.
Verdicts: H1 FAIL, H2 FAIL (unsound >10% and sol_keep<0.5), H3 FAIL
(T8 and D2 both blank0), H4 PASS.
Key improvement vs v5/v6: T2 and T4 no longer collapse under the corrected
optimizer (T2 blank88 vs0; T4 blank67 vs0); T8 still collapses, pointing to
a loop-count-dependent lr/stability limit (T8 lr0 should be lower, e.g.
~41-82, or per-loop scaling/regularization needed). No DLM transfer yet.
