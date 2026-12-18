# Pre-registration — maru_neural_v0.0006 LDT v6 (inference-loop sweep + low-lr T2)

Date: 2026-12-18 (UTC). Written after v5 (T1 learned: wrong_elim 0.876,
sol_keep 0.566, unsound 14.2%, blank 135/256; T2/T4/T8 diverged with
lr655; docs correction notes) and before any v6 held-out measurement.

## Setup
- Data: first 16 valid SD-TRAIN (D2: first 16 valid SD-TRAIN-SHUFFLED);
  held-out 32 valid + 8 invalid SD-HELDOUT; LDT state generator/targets same.
- Flags after reset: *tf-causal* 0, *tf-use-bias* 1, *tf-c-attn* 1,
  *lat-heads* 2, *lat-loop-avg* 1, *lat-skip-on-conflict* 0.
- Model S=16 C=4 D=16 FF=32 H=2 seed123; 3000 steps; schedule 3 segments
  (lr0, lr0/2, lr0/4 each 1000).
- Arms:
  - `T1_lr655`: train T=1, lr0=655 (same stable v5 T1; deterministic rerun).
  - `T2_lr328`: train T=2, lr0=328 to test whether lower lr removes loop
    training divergence.
  - `D2_shuf_T1`: train T=1 lr0=655 on shuffled labels (control).
- All arms evaluated on held-out at T_eval in {1,2,4,8,16}; primary for
  T2_lr328 is T_eval=2; primary for T1_lr655 is T_eval=1; loop sweep metrics
  are secondary/gated by H1.

## Metrics
Same tuple and derived wrong_elim, sol_keep, unsound_rate, blank_exact.

## Criteria
- H1 inference-loop scaling (T1_lr655): there exists T_eval in {2,4,8,16}
  with wrong_elim >= wrong_elim(T_eval=1)+0.15 AND sol_keep >=
  sol_keep(T_eval=1)+0.15, and that T_eval has unsound_rate <= 0.10.
- H2 low-lr loop training (T2_lr328 at T_eval=2): unsound_rate <= 0.10,
  wrong_elim >= 0.25, sol_keep >= 0.50.
- H3 shuffled control: D2_shuf_T1 at its best loop has sol_keep <=
  sol_keep(T1_lr655 at best loop) - 0.15 and blank_exact <=
  blank_exact(T1_lr655 at best loop) - 16.
- H4 symbolic invariant: 32/32 valid exact, 8/8 invalid unsat.
Negative/partial results kept; no post-hoc threshold change.
