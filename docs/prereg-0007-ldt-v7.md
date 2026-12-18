# Pre-registration — neurosym_v0.0007 LDT v7

Date: 2026-12-18 (UTC). Renamed series neurosym_v0.0007 (from
maru_neural_v0.0006), internal path src/neurosym/, Maru runtime v0.0005
(adaptive scale-invariant Q16 Adam kernel). Written before any v7 held-out
measurement.

## Changes / fixed setup (disclosed combined fix)
- Data: first 16 valid records SD-TRAIN (D2: first 16 valid
  SD-TRAIN-SHUFFLED); held-out SD-HELDOUT 32 valid + 8 conflict; LDT state
  generator/targets same as v2-v6.
- Flags after reset: *tf-causal* 0, *tf-use-bias* 1, *tf-c-attn* 1,
  *lat-heads* 2, *lat-loop-avg* 1 (reported loss averaged), *lat-bwd-no-avg*
  1 (backward gradients unscaled; removes Q16 1/T truncation),
  *lat-skip-on-conflict* 0, *lat-adam-hi* 1 (Maru v0.0005 adaptive Adam),
  *lat-adam-gmax* 2500000, *lat-wd* 6554 (AdamW weight decay 0.1 Q16).
- Model S=16 C=4 D=16 FF=32 H=2 seed123.
- Steps 2000; lr0=164 Q16 (~0.0025); schedule: linear warmup 10% (200
  steps) then cosine decay to 5% of lr0 (`ldt-lr-cos`, Q16 Taylor cos).
- Arms: A T={1,2,4,8} on SD-TRAIN; D2 shuffled T=8; D1=A T=1; C symbolic.
- Primary eval `ldt-eval-deduction` at T_eval=T_train; secondary T_eval=16
  descriptive only.

## Metrics/criteria (same derived metrics as v5)
- H1 loop scaling: wrong_elim_T8 >= wrong_elim_T1+0.15, sol_keep_T8 >=
  sol_keep_T1+0.15, unsound_rate_T8 <= 0.10, wrong_elim nondecreasing over
  T={1,2,4,8}.
- H2 soundness: some T>=2 with unsound_rate <= 0.10, wrong_elim >= 0.25,
  sol_keep >= 0.50.
- H3 control: D2 shuffled T8 sol_keep <= sol_keep_T8-0.15 and blank_exact
  D2 <= blank_exact_T8-16.
- H4 symbolic baseline: 32/32 valid exact, 8/8 invalid unsat.
Negative/partial outcomes kept; no post-hoc threshold changes.
