# Implementation deviation & retraction — flag reset order (found 2026-12-18)

## Defect
`tests/run_sudoku_arm.l`, `tests/test_sudoku_base.l`,
`tests/run_ldt_arm.l`, `tests/run_ldt_arm_v3.l` set `*tf-causal* 0` and
`*tf-use-bias* 1` BEFORE calling `(tf-reset-flags)`. `tf-reset-flags` resets
`*tf-causal*` to 1 and `*tf-use-bias*` to 0 (and now `*tf-c-attn*` to 0).
Therefore every formal sweep v1 (sudoku one-shot 4-arm), LDT v2, v3, v4
actually ran with:
- `*tf-causal* = 1` (causal mask), whereas all pre-registrations specify
  `*tf-causal* = 0` (bidirectional lattice attention),
- `*tf-use-bias* = 0`, whereas pre-registrations specify 1,
- `*tf-c-attn* = 0`.
The train-subset diagnostics used the same runner order issue where they
called a runner; direct diagnostic scripts also had the same set-then-reset
pattern except `test_lat_grad.l`.

## Consequence
Earlier reported held-out results (`out/sudoku_results.json`,
`out/ldt_results.json`, `out/ldt_v3_results.json`, `out/ldt_v4_results.json`,
and the corresponding result/negative conclusions in
`docs/sudoku-results-0006.md`, `docs/ldt-results-0006.md`,
`docs/release-0006.md`) are **RETRACTED as execution-invalid** with respect
to the pre-registered flags. They are preserved in
`out/retracted-flag-order/`.

## Correction
Runner/test flag order fixed to call `(tf-reset-flags)` first, then set
`*tf-causal* 0`, `*tf-use-bias* 1`, and `*tf-c-attn* 1`. No pre-registered
dataset, model, step count, lr schedule, metric, or threshold was changed.
Corrected sweeps rerun under the existing pre-registrations; corrected
results replace the retracted numbers in new result files (or same filenames
with clear header in the correction section of result docs).


## Corrected outcomes (executed 2026-12-18 with fixed flag order)
- v1 one-shot: exact 0/32 all arms; H1 FAIL, H2 PASS (vacuous), H3 FAIL,
  H4 PASS; T8 cell_ok collapse 120/512 (~chance).
- LDT v2: all arms unsound ~24-25%; T8/D2 collapse all-eliminate; H1/H2/H3
  FAIL, H4 PASS.
- LDT v3: T1/T2/T4 unsound 19.6-20.4%, blank 76-88/256; T8/D2 collapse;
  H1/H2/H3 FAIL, H4 PASS.
- LDT v4: valid arms unsound ~24-25%, blank 60-69/256; D2 collapse;
  H1/H2/H3 FAIL, H4 PASS; pre-registered sound metric fails to reward
  precision when D2 collapses.
- Corrected 4-puzzle LDT diagnostic T=1 600 steps: (4, 97, 2, 2, 2, 30,
  0, 0) at T=1; T=16 degrades to (4,103,22,4,0,10,0,0).
- Conclusions: implementation path/flag fix/optimization validated; all
  pre-registered loop-scaling hypotheses remain unsupported; no DLM
  transfer. `verify_sudoku.sh` and `verify_ldt.sh` pass on corrected JSON.
