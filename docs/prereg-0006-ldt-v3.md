# Pre-registration — maru_neural_v0.0006 LDT-state v3 (loop / budget correction)

Date: 2026-12-18 (UTC). Written after the v2 sweep (all arms collapsed at
T_eval=16; docs/ldt-deviations.md) and after a train-subset diagnostic only.
No held-out measurement of v3 has been run at registration time.

## Changes relative to v2 (disclosed and fixed before measuring)
- Train subset: first 16 valid records of SD-TRAIN (or of SD-TRAIN-SHUFFLED
  for control), fixed order; training states generated as in v2 (kinds 0..4
  cycling by step mod 5, seed step*131+7). Held-out unchanged: 32 valid + 8
  conflict SD-HELDOUT.
- Steps: 1000 per example, same Adam schedule lr0=655 segmented
  655/328/164 at 333/333/334 steps; same model S=16 C=4 D=12 FF=24, seed
  123, T in {1,2,4,8}, *tf-causal*=0, *tf-use-bias*=1,
  *lat-skip-on-conflict*=0, sup=1.
- Primary evaluation: `ldt-eval-deduction` at T_eval=T (the trained loop
  count). Secondary descriptive: same model at T_eval=16 (recorded for all
  arms in `out/ldt_v3_results.json`; not used for H1-H3 verdicts).
- Arms: A T={1,2,4,8} on SD-TRAIN subset; D2 shuffled T=8 on
  SD-TRAIN-SHUFFLED valid subset; D1 = A T=1; C = symbolic baseline.

## Metrics
Same `ldt-eval-deduction` tuple (valid_n, deduced, unsound, puzzles_unsound,
solved_exact, blank_cell_exact, conflict_tp_invalid, conflict_fn_invalid),
deduction threshold raw BCE logit < 0. Derived sound = deduced - unsound,
unsound_rate = unsound / max(deduced,1).

## Pre-registered hypotheses/criteria (primary eval T)
- H1 loop scaling: sound_T8 >= 1.25 * sound_T1 (sound_T1 > 0),
  blank_cell_exact_T8 >= blank_cell_exact_T1 + 32,
  unsound_rate_T8 <= 0.10, and sound nondecreasing over T={1,2,4,8}.
  Falsifier: any condition fails; negative kept.
- H2 soundness: at least one T>=2 has unsound_rate <= 0.10 and
  sound_deductions >= 100.
- H3 controls: D2 shuffled T=8 blank_cell_exact <= T8 blank_cell_exact - 32
  and sound_D2 < sound_T8.
- H4 symbolic baseline: 32/32 valid exact and 8/8 invalid unsat.
- Secondary observation (no pass/fail gate): T_eval=16 degradation is
  reported for each arm; if it degrades, record as loop-transfer limit.
