# maru_neural_v0.0006 — renamed series + neurosymbolic pointer probe

## Folder rename
- `transformer_v0.0004` -> `maru_neural_v0.0006`; internal `src/transformer/` ->
  `src/neural/`; channel/tools/docs/verify paths updated; markers
  `MN0006-TRANSFORMER-ALL-PASS` / `MN0006-ALL-SUITES-PASS`.
- External dependency remains `maru_v0.0003` (default `MARU_ROOT`).
- Baseline parity preserved: `bash verify.sh` -> `MN0006-TRANSFORMER-ALL-PASS`.

## Neurosymbolic probe 1: neural attention pointer -> symbolic executor
- Added `src/neural/neurosym.l` and `tools/neurosym_probe.py`.
- Definition: at each body target position, extract a discrete pointer
  `argmax_s attention[head,t,s]`; symbolic executor outputs `input[pointer]`.
  This tests whether a head exposes a reusable symbolic pointer rule.
- Trained Copy L3 2000 steps with decay (655→328→164), seed 12345; evaluated
  L3 held-out and L4 OOD (table in `docs/neurosym-0005-probe1.md`):
  - **base**: neural L3 8/8 exact loss141; head0 pointer symbolic body **8/8**
    (ptr token 24/24) — near-perfect pointer rule on trained length; L4 neural
    token33/160, pointer body 0/32, ptr token 34/128.
  - **ste**: neural L3 0/8; pointer body 0/8 (2/24); L4 neural token10/160.
  - **content** (`pos_none` + L1 content-key score): neural L3 13/32 token
    loss93398; pointer body 0/8 (5/24); L4 neural token41/160, pointer 26/128.
  - **rel** (`pos_none` + learnable relative head bias): neural L3 15/32 token
    loss65598; pointer body 0/8 (2/24); L4 neural token46/160, pointer16/128.
- Interpretation: the baseline learned head is a clean discrete pointer on L3
  and executes symbolically exactly there, but the pointer is length-specific
  (fails L4). The first relative/content-key variants did not learn a reusable
  pointer within 2000 steps. Next: improve the symbolic executor interface
  (relative-variable pointer / content-key binding), test longer budgets and
  multi-seed, and pair with DLM content-key cell routing.

## Follow-up: offset-program neurosymbolic probe
Added `ns-offset-program-example` / `ns-eval-offset-all` in `src/neural/neurosym.l`
and integrated emits into `tools/neurosym_probe.py`. On the saved Copy L3
checkpoint (`checkpoints/copy_l3.model`), head0 infers offset 3 on all L3 held-out
examples and symbolic executor gets body exact 8/8 (24/24); on L4 it still infers
offset 3 and gets 0/32 body exact (0/128 tokens). This isolates the remaining
failure as a length-dependent offset constant rather than pointer extraction or
symbolic execution failure.
