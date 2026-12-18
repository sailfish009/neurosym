> **RETRACTED (2026-12-18):** The v2/v3/v4 diagnostic/run statements below
> were produced with the flag-order bug (causal/bias-off). Corrected outcomes
> are in `docs/ldt-results-0006.md` and
> `docs/implementation-deviation-flag-order.md`; originals in
> `out/retracted-flag-order/`.

# Deviations / follow-up log — maru_neural_v0.0006 LDT experiments

## v2 LDT-state sweep (docs/prereg-0006-ldt-states.md) — completed as registered
- Result: all arms T=1,2,4,8 and shuffled T=8 collapsed at T_eval=16:
  eval tuple (32, 1024, 256, 32, 0, 0, 0, 8) for every arm
  (deduced=1024 of 1024 alive blank candidates, unsound=256 = all solution
  candidates, blank_cell_exact=0, invalid conflict_tp=0).
- Verdicts: H1 FAIL, H2 FAIL, H3 FAIL, H4 PASS. No thresholds changed.
- Post-formal train-subset diagnostic (4 valid train puzzles, T=1, 600
  LDT-state steps): at T_eval=1 the model learned deduction:
  (4, 98, 3, 3, 1, 29, 0, 0) = 98 deductions, 3 unsound (3.1%), blank
  cell exact 29/32, solved_exact 1/4. At T_eval=8/16 the same model
  degraded (unsound 24/26, blank exact 8/6). This diagnosed two confounds:
  (a) 600 steps on 80 puzzles is only 7.5 visits/puzzle; (b) T_eval=16 is
  out-of-distribution for models trained at T=1..4.
- Follow-up v3 (pre-registered in docs/prereg-0006-ldt-v3.md): use a fixed
  16-puzzle valid train subset, 1000 steps, primary evaluation at the
  trained loop count T, plus descriptive T_eval=16 secondary.
