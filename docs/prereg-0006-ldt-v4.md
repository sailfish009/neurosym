# Pre-registration — maru_neural_v0.0006 LDT-state v4 (4-puzzle fit regime)

Date: 2026-12-18 (UTC). Written after v3 completed (H1/H2/H3 FAIL, H4
PASS; docs/ldt-results-0006.md) and before any held-out measurement of v4.
The train-subset diagnostic in v2 showed 4 valid train puzzles + 600 steps
T=1 fits at T_eval=1 (98 deduced, 3 unsound, blank_cell_exact 29/32). v4
tests whether this fitting regime generalizes to held-out and whether more
loops help there.

## Fixed setup
- Train: first 4 valid records of SD-TRAIN (D2: first 4 valid records of
  SD-TRAIN-SHUFFLED). Held-out unchanged: 32 valid + 8 conflict SD-HELDOUT.
- State generation and LDT targets identical to v2/v3 (kinds 0..4 cycling
  by step mod 5, seed step*131+7; *lat-skip-on-conflict*=0).
- Steps 600, lr0=655 schedule 655/328/164 (200 each); model seed123,
  S=16 C=4 D=12 FF=24, T={1,2,4,8}, *tf-causal*=0, *tf-use-bias*=1, sup=1.
- Arms: A T={1,2,4,8}; D2 shuffled T=8; D1=A T=1; C symbolic baseline.
- Primary eval: `ldt-eval-deduction` at T_eval=T_train; secondary: T_eval=16
  (descriptive only).
- Same metrics/hypotheses thresholds as v3:
  - H1: sound_T8 >= 1.25*sound_T1 (sound_T1>0), blank_cell_exact_T8 >=
    blank_cell_exact_T1+32, unsound_rate_T8<=0.10, sound nondecreasing
    T=1,2,4,8.
  - H2: some T>=2 with unsound_rate<=0.10 and sound>=100.
  - H3: D2 blank_cell_exact <= T8 blank_cell_exact-32 and sound_D2<sound_T8.
  - H4: symbolic 32/32 valid exact, 8/8 invalid unsat.
No post-hoc threshold changes; negative result kept.
