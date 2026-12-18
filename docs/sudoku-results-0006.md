> **RETRACTION NOTICE (2026-12-18):** All numbers in the original body
> below were produced with a flag-order bug (`tf-reset-flags` called after
> setting `*tf-causal*`/`*tf-use-bias*`), so the runs were causal and
> bias-off instead of the pre-registered bidirectional/bias-on setup.
> They are retracted as execution-invalid; originals are preserved in
> `out/retracted-flag-order/`. See the **Corrected rerun** section at the
> end of this file and `docs/implementation-deviation-flag-order.md`.

# 4-arm 4x4 Sudoku lattice-deduction toy — results (maru_neural_v0.0006)

Pre-registration: `docs/prereg-0006-sudoku.md` (SHA-256
`c35a5b17ef5e4344cb9aa55564db436b530a42591d91d91d91c67b7f8e47dc77`,
`out/prereg-0006-sudoku.sha256`). No thresholds, data, arms, steps, or
metrics were changed after it was written.

## Run
Command: `python3 tools/run_sudoku_sweep.py` (all five arms launched in
parallel on the 16-core host; wall seconds are concurrent wall times, not
isolated benchmarks). Raw outputs: `out/sudoku_arm_*.txt`,
`out/sudoku_results.json`, `out/sudoku_sweep.log`. Fast gate:
`bash verify.sh` includes `G-SUDOKU-BASE` (dataset/encoding/symbolic/forward).

Fixed config: S=16 C=4 D=12 FF=24 single head, T tied bidirectional loops,
fixed row/col/box position features in h0, deep supervision sup=1, Q16 Adam,
600 per-example steps, lr0=655 schedule (655/328/164, 200 steps each), model
init seed 123, T_eval=16. Train: 80 valid unique 8-clue + 16 conflict;
held-out: 32 valid unique + 8 conflict.

## Symbolic baseline C (H4)
`sd-solve` (packed LATSTATE candidate grid + unit propagation + trail DFS)
on held-out: 32/32 valid solved and exact, 8/8 invalid detected unsat,
0 backtracks, 40 nodes. On train: 80/80 valid exact, 16/16 invalid unsat.
The 8-clue 4x4 puzzles are solved by unit propagation alone, so this
baseline is easy and does not exercise DFS backtracking.

## Neural loop sweep A + assurance B
Held-out eval tuple order: `(valid_n exact cell_ok valid_sol unsound wrong
conflict_tp conflict_fn cand_exact)`. Assurance tuple order: `(valid_n
accepted rejected accepted_exact accepted_wrong fallback_solved
unsound_accepted invalid_n conflict_tp kernel_invalid_unsat)`.

| arm | T | train last loss | exact | cell_ok/512 | valid_sol | unsound | conf_tp/8 | cand_exact | wall_s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A_T1 | 1 | 2,086,822 | 0 | 333 | 0 | 32 | 0 | 0 | 195.5 |
| A_T2 | 2 | 4,604,072 | 0 | 338 | 0 | 32 | 0 | 0 | 288.7 |
| A_T4 | 4 | 8,946,156 | 0 | 328 | 0 | 32 | 0 | 0 | 451.8 |
| A_T8 | 8 | 16,001,062 | 0 | 330 | 0 | 32 | 0 | 0 | 715.1 |
| D2 shuffled T8 | 8 | 30,494,799 | 0 | 128 | 0 | 32 | 0 | 0 | 715.9 |

Note: last-loss values are summed over T deep-supervision loops and are not
comparable across T; training-sum/last for A_T1 was 1,078,484,563/2,086,822
and for D2 was 15,400,483,619/30,494,799.

Assurance B (same trained models, T_eval=16):
- every arm: accepted=0, rejected=32, accepted_exact=0, fallback_solved=32,
  unsound_accepted=0, kernel_invalid_unsat=8/8.
- Neural conflict head: conflict_tp=0/8 for every arm.
- Thus kernel assurance had zero unsound accepted proposals, but coverage
  was 0/32: the kernel rejected every neural proposal and symbolic fallback
  solved all of them. On this split the assurance pass is formally satisfied
  and empirically vacuous (no accepted neural answer, no assurance benefit
  over the symbolic baseline; only fallback cost 32 calls).

## Verdicts against pre-registered criteria
- H1 loop scaling: **FAIL**. Exact=0 for every T; cell_ok is non-monotone
  (333, 338, 328, 330) and within ~1-2% of the trivial clue-copy baseline
  (8 clue cells correct + 8 blank guesses at 25% = 320/512 = 62.5%; models
  are 64.1-66.0%). No evidence that more loops improve solving.
- H2 assurance: **PASS (vacuous)**. unsound_accepted=0 and
  accepted_exact=accepted=0, fallback_solved=rejected=32; however accepted=0
  so the gate only exercised reject+fallback. Do not cite as assurance gain.
- H3 controls: **FAIL on the pre-registered exact criterion** (D2 exact=0 is
  not < T8 exact=0 because both are 0; D1=T1=0 is not < T8=0). The
  shuffled-label control does show a clear local-signal collapse:
  cell_ok=128/512 (=25.0% chance) vs 328-338/512 for label-trained arms,
  and much higher loss.
- H4 symbolic: **PASS** (32/32 valid exact, 8/8 invalid unsat).

## Diagnostic probe (after formal result; training subset only, no held-out)
To separate implementation/optimizer failure from training-budget/data
ratio, a 4-example training subset (first 4 SD-TRAIN valid puzzles) was
trained T=1 with the same architecture/Adam schedule:
- 200 steps: last loss 328,941; train exact 1/4, cell_ok 61/64 (95.3%).
- 600 steps: last loss 104,424; train exact 4/4, cell_ok 64/64,
  valid_sol 4/4, cand_exact 4/4.
This proves the Q16 forward/backward/Adam path can fit small data (600
steps on 96 records is only ~6.25 epochs, far fewer example-passes than the
probe). It does NOT prove generalization capacity; formal held-out result
remains the negative result above. No held-out threshold or model was
changed from the probe.

## Interpretation / limits
- Formal negative result kept: the toy model at this scale/budget does not
  learn 4x4 Sudoku solving; the pre-registered loop-scaling hypothesis is
  unsupported. The likely bottleneck is example-passes/optimization budget
  (and possibly capacity/single-head position interface), not a broken
  gradient (G-LAT-GRAD FD max 1791 Q16; 4-example probe fits exactly).
- Symbolic baseline is trivial on 8-clue puzzles; a harder clue split
  (e.g. 4-6 clues requiring backtracking) is needed for a meaningful
  symbolic-vs-neural efficiency comparison.
- DLM transfer criterion is not met (no equal/better held-out solving with
  lower active resource plus shuffled-label collapse on the target task);
  do not transfer loop/assurance claims from this run to DLM.

## Additional post-formal diagnostic (training subset only)
16 valid train puzzles (first 16 SD-TRAIN), T=1, 600 steps same schedule:
last loss 761,260; train exact 2/16, cell_ok 224/256 (87.5%),
valid_sol 2/16, cand_exact 1/16. Combined with the 4-example probe
(600 steps -> 4/4 exact), this indicates the 600-step/600-example-pass
budget fits only a handful of examples at this model scale; the formal
held-out negative result is explained by optimization/data-volume limits
of the registered budget, not a gradient failure. No formal criterion was
changed; a future pre-registered follow-up should use more example-passes
or a smaller train set / larger capacity.


## Corrected rerun (2026-12-18, same pre-registration/thresholds)

Flag order fixed: `(tf-reset-flags)` first, then `*tf-causal* 0`,
`*tf-use-bias* 1`, `*tf-c-attn* 1`; Maru runtime upgraded to v0.0004
(C batch row kernels). Same dataset, model, 600 steps, lr schedule.

| arm | T | train last | exact | cell_ok/512 | unsound | conf_tp/8 | wall_s |
|---|---:|---:|---:|---:|---:|---:|---:|
| A_T1 | 1 | 1,054,868 | 0 | 332 | 32 | 0 | 41.8 |
| A_T2 | 2 | 3,801,597 | 0 | 334 | 32 | 0 | 63.8 |
| A_T4 | 4 | 9,590,230 | 0 | 316 | 32 | 0 | 97.6 |
| A_T8 | 8 | 30,571,679 | 0 | 120 | 32 | 0 | 152.3 |
| D2 shuffled T8 | 8 | 30,494,436 | 0 | 125 | 32 | 0 | 152.7 |

Assurance all arms: accepted 0, rejected 32, fallback solved 32/32,
unsound_accepted 0; T8 cell_ok collapses to ~chance (120-125/512) and loss
is ~3x T4 (Q16 T8 training instability at lr655 schedule).
Verdicts unchanged: H1 FAIL, H2 PASS (vacuous, coverage 0), H3 FAIL, H4 PASS.
Corrected train-subset diagnostic (4 valid LDT train puzzles, T=1, 600
steps): eval T=1 (4, 97, 2, 2, 2, 30, 0, 0) = 2.1% unsound, blank 30/32,
exact solved 2/4; at T=16 degrades to (4, 103, 22, 4, 0, 10, 0, 0).
