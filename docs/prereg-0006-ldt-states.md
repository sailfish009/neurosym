# Pre-registration — maru_neural_v0.0006 LDT-state-conditioned training (follow-up)

Date: 2026-12-18 (UTC). Written after formal one-shot sweep
(`docs/sudoku-results-0006.md`) and before any held-out measurement of this
follow-up. Motivation from the LDT reference code: training states are partial
candidate-lattice states with LDT targets, not only initial clues. The prior
one-shot result (exact 0/32) motivated correcting the training distribution.

## Fixed data/states
Same fixed dataset `src/neural/sudoku_data.l` (SD-TRAIN 96 = 80 valid + 16
conflict; SD-TRAIN-SHUFFLED 96; SD-HELDOUT 40 = 32 valid + 8 conflict).
Training uses only valid records (conf=0). Each training step generates one
candidate state deterministically for record `step mod 80` and kind
`step mod 5` (seed `step*131+7`), via `ldt-gen-x`:
- kind 0: initial clue state (given one-hot, blanks all 4 alive)
- kind 1: consistent random (wrong candidates alive with 70%)
- kind 2: near-solved correct (wrong alive 15%)
- kind 3: wrong-branch conflict (first blank fixed to a wrong singleton; rest
  consistent with 10% wrong alive)
- kind 4: moderate consistent (wrong alive 35%)
Targets: BCE target = alive-state * solution one-hot (all other entries 0);
CE target masked to -1 on given cells; conflict target = 1 iff some cell lost
its solution candidate. `*lat-skip-on-conflict* 0` so BCE (and masked CE)
apply on conflict states too; CE loss/backward now skip target < 0.
State-conditioned training: 600 per-example steps, same schedule lr0=655
(655/328/164, 200 each), model seed 123, S=16 C=4 D=12 FF=24 single head,
T in {1,2,4,8}, T_eval=16, *tf-causal*=0, *tf-use-bias*=1, sup=1.

## Arms
- A — LDT-state loop sweep T={1,2,4,8}; 600 steps LDT-state training; eval
  one-pass deduction from initial heldout state with T_eval=16.
- D2 — shuffled-label control: same states/puzzles but solutions from
  SD-TRAIN-SHUFFLED, T=8, 600 steps, eval same.
- D1 — static control is T=1 of A.
- C — symbolic baseline from prior gate (32/32 valid exact, 8/8 invalid unsat).

## Metrics (heldout valid 32; blank cells=256; wrong candidates total 768)
`ldt-eval-deduction` tuple after T_eval=16 one forward from initial state:
- valid_n, deduced, unsound (deduced candidate equals solution),
  puzzles_unsound, solved_exact, blank_cell_exact (cell alive set equals
  solution singleton among 8 blanks; max 256),
  conflict_tp_invalid (of 8), conflict_fn_invalid.
Threshold for deduction: raw BCE logit < 0 (sigmoid < 0.5; equivalent to
LDT's weighted pos4/neg0.5 threshold ~0.1 up to logit shift).
Derived: sound = deduced - unsound; unsound_rate = unsound / max(deduced,1).

## Pre-registered hypotheses/criteria
- H1 loop scaling: for T=8 vs T=1 at T_eval=16:
  sound_T8 >= 1.25 * sound_T1 (with sound_T1>0), blank_cell_exact_T8 >=
  blank_cell_exact_T1 + 32 (>=1 blank cell per heldout on average), and
  unsound_rate_T8 <= 0.10; additionally sound is nondecreasing across
  T={1,2,4,8}. Falsifier: any condition fails; negative result kept.
- H2 soundness/learning: at least one T>=2 has unsound_rate <= 0.10 and
  sound_deductions >= 100; otherwise no usable deduction learning.
- H3 controls: D2 shuffled T=8 blank_cell_exact <= blank_cell_exact_T8 - 32
  and sound_D2 < sound_T8 (and D1<T8 via H1).
- H4 symbolic baseline invariant: 32/32 valid exact and 8/8 invalid unsat.
- DLM transfer criterion unchanged: only after positive loop advantage with
  lower active resource and shuffled collapse.

## Deviation handling
Any change after this file is recorded in `docs/ldt-deviations.md`; no
post-hoc threshold adjustment. Diagnostics on training subset only are
disclosed separately and never used as heldout criteria.
