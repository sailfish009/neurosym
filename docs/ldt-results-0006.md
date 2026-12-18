> **RETRACTION NOTICE (2026-12-18):** All v2/v3/v4 numbers in the original
> body below were produced with the flag-order bug (causal/bias-off). They
> are retracted as execution-invalid; originals in
> `out/retracted-flag-order/`. Corrected reruns are at the end of this file.

# LDT-state-conditioned follow-up results (maru_neural_v0.0006)

See `docs/sudoku-results-0006.md` for the first one-shot 4-arm run.
Preregistrations and hashes: `docs/prereg-0006-ldt-states.md`
(`e61c6424...`), `docs/prereg-0006-ldt-v3.md` (`50b36ea9...`).
Deviations/follow-up rationale: `docs/ldt-deviations.md`.

## v2 (80 valid train, 600 steps, primary eval T_eval=16)
All five arms (T=1,2,4,8 and shuffled T=8) gave the same held-out tuple
`(32, 1024, 256, 32, 0, 0, 0, 8)`: every one of the 1024 alive blank
candidates was eliminated, including all 256 solution candidates
(unsound_rate 25.0% = random), blank_cell_exact=0, invalid conflict_tp=0.
Verdicts: H1 FAIL, H2 FAIL, H3 FAIL, H4 PASS (symbolic 32/32 valid, 8/8
invalid unsat). `out/ldt_results.json`.

Post-formal train-subset diagnostic (4 valid train puzzles, T=1, 600
steps, eval T=1 on the same 4): tuple `(4, 98, 3, 3, 1, 29, 0, 0)`:
98 deductions, only 3 unsound (3.1%), blank_cell_exact 29/32, exact solved
1/4. At T_eval=8/16 the same model degraded (`120/24/8`, `121/26/6`),
showing both undertraining on 80 records and T_eval=16 OOD for T=1.

## v3 (16 valid train subset, 1000 steps, primary eval T_eval=T_train)
Truncated tuple `(valid_n, deduced, unsound, puzzles_unsound, solved_exact,
blank_cell_exact)`; full tuples in `out/ldt_v3_results.json`.

| arm | T | train last | eval@T deduced/unsound/puzuns/solved/blank | eval@16 blank | wall_s |
|---|---:|---:|---|---:|---:|
| A_T1 | 1 | 749,012 | 935 / 236 / 32 / 0 / 20 | 5 | 201.9 |
| A_T2 | 2 | 1,468,124 | 974 / 241 / 32 / 0 / 12 | 20 | 349.8 |
| A_T4 | 4 | 3,149,771 | 969 / 236 / 32 / 0 / 20 | 27 | 604.5 |
| A_T8 | 8 | 5,810,104 | 971 / 241 / 32 / 0 / 15 | 15 | 1029.6 |
| D2 shuffled T8 | 8 | 8,802,491 | 981 / 249 / 32 / 0 / 7 | 7 | 1030.0 |

(Conflict TP on 8 invalid held-out = 0 for all; conflict FN=8.)
All arms remain near random elimination (unsound ~24-25%) with low
blank_cell_exact (7-27 of 256), exact solved 0/32.
Verdicts: H1 FAIL, H2 FAIL, H3 FAIL, H4 PASS.
Wall times are recorded in `out/ldt_v3_results.json`; all arms ran
concurrently and are excluded from the scientific criteria.

## Interpretation so far
The LDT-style state-conditioned objective and gradient path work (4-puzzle
T=1 train diagnostic fits 29/32 blank cells with 3.1% unsound), and the
shuffled-label control collapses (blank 7 vs 15 at T8). Remaining bottleneck
is example-pass count / train-diversity tradeoff: 16 puzzles × 62.5 passes
(1000 steps) still undertrains; 80 puzzles × 7.5 passes likewise. A further
pre-registered v4 tests the 4-puzzle regime that fits, to measure held-out
generalization and loop scaling there.

## v4 (4 valid train subset, 600 steps, fit regime; eval@T primary)
Pre-registration `docs/prereg-0006-ldt-v4.md` (`4fe8a3d6...`).
Truncated tuple `(valid_n, deduced, unsound, puzzles_unsound, solved_exact,
blank_cell_exact)`:

| arm | T | train last | eval@T deduced/unsound/blank | eval@16 blank | wall_s |
|---|---:|---:|---|---:|---:|
| A_T1 | 1 | 174,992 | 777 / 195 / 54 | 11 | 131.7 |
| A_T2 | 2 | 543,638 | 768 / 197 / 55 | 48 | 226.5 |
| A_T4 | 4 | 2,068,488 | 787 / 200 / 56 | 58 | 387.0 |
| A_T8 | 8 | 716,250 | 761 / 189 / 59 | 55 | 638.8 |
| D2 shuffled T8 | 8 | 2,409,861 | 782 / 190 / 52 | 54 | 640.6 |

All arms: puzzles_unsound=32/32, solved_exact=0/32, unsound_rate ~24-26%
(random elimination rate), conflict_tp invalid=0/8. Blank_cell_exact rises
slightly with T (54,55,56,59 of 256) but the unsound rate stays at the
random-prior level and the shuffled control is close (52 vs 59).
Verdicts: H1 FAIL, H2 FAIL, H3 FAIL, H4 PASS (symbolic 32/32, 8/8).
`out/ldt_v4_results.json`.

## Overall mechanism readout (all formal runs)
- Implementation path validated: grad gate FD max 1791 Q16; on 4 train
  puzzles T=1 600 steps fits training states (98 deduced, 3 unsound, blank
  exact 29/32 at T=1).
- Held-out generalization is not achieved by the current tiny single-head
  model/budget in any of the three pre-registered sweeps: v2 (80 train,
  600 steps, T_eval16), v3 (16 train, 1000 steps, eval@T), v4 (4 train,
  600 steps, eval@T). Unsound deduction rate stays ~24-26% (chance),
  blank_cell_exact at most 59/256, solved_exact 0/32.
- Loop scaling hypothesis (T8 > T1) is unsupported under these regimes;
  v4 shows only a small monotone blank-cell trend (+5/256 from T1 to T8)
  without soundness gain and with shuffled control close (52/256).
- DLM transfer criterion is not met (no loop advantage on held-out, no
  lower-resource + shuffled collapse on target task). No DLM tree change
  made on this basis.


## Corrected reruns (v2/v3/v4; flag order fixed, Maru v0.0004 C fast path)

### v2 corrected (80 train, 600 steps, eval T_eval=16)
Tuple `(valid_n, deduced, unsound, puzzles_unsound, solved, blank_exact,
conf_tp, conf_fn)`:
- A_T1: (32, 1015, 250, 32, 0, 6, 0, 8), wall 72.5s
- A_T2: (32, 992, 242, 32, 0, 14, 0, 8), wall 115.1s
- A_T4: (32, 982, 236, 32, 0, 20, 0, 8), wall 185.0s
- A_T8: (32, 1024, 256, 32, 0, 0, 0, 8), wall 285.9s (all-eliminate collapse)
- D2 shuffled T8: (32, 1024, 256, 32, 0, 0, 0, 8)
Verdicts: H1 FAIL, H2 FAIL, H3 FAIL, H4 PASS.

### v3 corrected (16 valid train subset, 1000 steps, primary eval@T)
| arm | T | train last | eval@T ded/uns/blank | eval@16 ded/uns/blank | wall_s |
|---|---:|---:|---|---|---:|
| A_T1 | 1 | 595,095 | 829/169/82 | 1003/249/7 | 106.8 |
| A_T2 | 2 | 783,731 | 838/171/76 | 821/190/66 | 167.4 |
| A_T4 | 4 | 1,885,975 | 820/161/88 | 795/145/110 | 257.9 |
| A_T8 | 8 | 23,880,949 | 1024/256/0 | 1024/256/0 | 355.4 |
| D2 shuffled T8 | 8 | 19,258,123 | 1024/256/0 | 1024/256/0 | 355.9 |

All puzzles_unsound=32/32, solved=0, invalid conflict_tp=0/8.
Verdicts: H1 FAIL, H2 FAIL, H3 FAIL, H4 PASS.

### v4 corrected (4 valid train subset, 600 steps, primary eval@T)
| arm | T | train last | eval@T ded/uns/blank | eval@16 ded/uns/blank | wall_s |
|---|---:|---:|---|---|---:|
| A_T1 | 1 | 98,924 | 785/193/61 | 864/213/43 | 73.3 |
| A_T2 | 2 | 161,828 | 781/186/69 | 776/180/76 | 115.7 |
| A_T4 | 4 | 348,138 | 772/195/60 | 770/197/59 | 184.8 |
| A_T8 | 8 | 1,304,771 | 775/193/63 | 770/190/66 | 286.2 |
| D2 shuffled T8 | 8 | 18,242,591 | 1024/256/0 | 1024/256/0 | 286.2 |

Verdicts: H1 FAIL, H2 FAIL, H3 FAIL, H4 PASS.
Post-hoc observation: D2 shuffled control now shows a clear label-dependence
collapse to all-negative elimination (blank 0 vs 63 for valid T8), but
because eliminating all candidates produces `sound = deduced - unsound =
768` (all 768 wrong blank candidates eliminated), the pre-registered H3
`sound_D2 < sound_T8` condition fails (768 > 582). Soundness rate stays
~24-25% for valid arms and 25% for the collapse. The chosen `sound` metric
is not precision-aware; this is a measurement-design defect for future
preregistration, not a passed criterion.

## v5 (D16 FF32 H2 loop-averaged loss, 16 train, 3000 steps, lr655)
Pre-registration `docs/prereg-0006-ldt-v5.md` (`c136d239...`).
- A_T1: eval@1 `(32, 784, 111, 32, 0, 135, 0, 8)`;
  wrong_elim 0.876, sol_keep 0.566, unsound_rate 14.2%, blank 135/256,
  solved 0/32, eval@16 degrades to ded 1015/uns252/blank 4.
- A_T2/T4/T8 and D2_shuf: all-eliminate collapse at eval@T
  `(32, 1024, 256, 32, 0, 0, 0, 8)`; train last loss 2.4-3.0M vs T1 278k
  (loop training instability; T2 low-lr tested in v6 still collapsed).
- Verdicts: H1 FAIL, H2 FAIL, H3 FAIL, H4 PASS.
- Mechanism readout: capacity + loop-avg + corrected flags yield the first
  substantial held-out deduction learning at T=1 (unsound 14.2%, blank
  52.7%, wrong_elim 87.6%), while loop training at T>=2 diverges.

## v6 (inference-loop sweep + low-lr T2)
Pre-registration `docs/prereg-0006-ldt-v6.md` (`bb5800f5...`), run ~129-186s/arm.
- T1_lr655 (same deterministic model):
  eval loop 1: ded784/uns111/blank135 sol_keep .566/unsound .142
  eval loop 2: ded917/uns181/blank75 sol_keep .293/unsound .197
  eval loop 4: ded1012/uns250/blank6 sol_keep .023/unsound .247
  eval loop 8: ded1014/uns251/blank5 sol_keep .020/unsound .248
  eval loop 16: ded1015/uns252/blank4 sol_keep .016/unsound .248
- T2_lr328 (T=2, lr0=328): collapse at all eval loops (1024/256/blank0).
- D2_shuf_T1 (shuffled labels, lr655): collapse at all eval loops.
- Verdicts: H1 inference-loop scaling FAIL (more loops monotonically reduce
  sol_keep and raise unsound_rate), H2 low-lr T2 FAIL, H3 shuffled control
  PASS (sol_keep 0 <= .566-.15, blank 0 <= 135-16), H4 PASS.
- Mechanism readout: the T=1 deducer is label-sensitive and sound-ish
  (14.2% unsound, 52.7% blank exact, 0 solved), but repeated loop application
  degrades it instead of refining it; loop training T>=2 remains unstable.
  No DLM transfer (no loop advantage; T1 partial only).
