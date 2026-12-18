# Pre-registration — maru_neural_v0.0006 LDT-state v5 (capacity + averaged loops)

Date: 2026-12-18 (UTC). Written before any v5 held-out measurement, after
corrected v2/v3/v4 reruns and the Maru v0.0004 C-kernel speedup. v5 is a
disclosed combined scale-up (capacity + loop-loss averaging + budget), not a
single-variable ablation; if positive, follow-up ablations isolate which
change matters.

## Fixed setup
- Data: first 16 valid records of SD-TRAIN (D2: first 16 valid of
  SD-TRAIN-SHUFFLED); held-out unchanged SD-HELDOUT 32 valid + 8 conflict.
  LDT-state generator/targets identical to v2-v4 (kinds 0..4 cycling,
  seed step*131+7, *lat-skip-on-conflict*=0).
- Flags after reset: `*tf-causal* 0`, `*tf-use-bias* 1`, `*tf-c-attn* 1`,
  `*lat-heads* 2`, `*lat-loop-avg* 1` (per-loop loss and gradients divided
  by T; exact Q16 1/T for T=1,2,4,8).
- Model: S=16 C=4 D=16 FF=32, H=2 (DH=8), single looped block, seed123.
- Optimizer: 3000 steps, lr0=655 schedule 655/328/164 (1000 each), Q16 Adam
  same as before.
- Arms: A T={1,2,4,8} on SD-TRAIN subset; D2 shuffled T=8; D1=A T=1;
  C symbolic baseline.
- Primary eval: `ldt-eval-deduction` at T_eval=T_train; secondary
  `T_eval=16` descriptive only.

## Metrics
From tuple (valid_n, deduced, unsound, puzzles_unsound, solved_exact,
blank_cell_exact, conflict_tp, conflict_fn):
- `wrong_elim = (deduced - unsound) / 768` (fraction of the 768 wrong blank
  candidates eliminated; precise recall-like)
- `sol_keep = (256 - unsound) / 256` (fraction of 256 solution candidates
  kept; protects against all-eliminate collapse)
- `unsound_rate = unsound / max(deduced,1)`, `blank_cell_exact / 256`,
  `solved_exact / 32`, invalid conflict_tp / 8.

## Pre-registered hypotheses
- H1 loop scaling: wrong_elim_T8 >= wrong_elim_T1 + 0.15,
  sol_keep_T8 >= sol_keep_T1 + 0.15, unsound_rate_T8 <= 0.10, and
  wrong_elim nondecreasing across T={1,2,4,8}.
- H2 usable soundness: some T>=2 with unsound_rate <= 0.10,
  wrong_elim >= 0.25, and sol_keep >= 0.50.
- H3 control: sol_keep_D2 <= sol_keep_T8 - 0.15 and
  blank_cell_exact_D2 <= blank_cell_exact_T8 - 16.
- H4 symbolic baseline invariant: 32/32 valid exact, 8/8 invalid unsat.
- Secondary (no gate): T_eval=16 values; negative/partial outcomes kept.
