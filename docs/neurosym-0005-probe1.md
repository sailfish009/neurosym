# maru_neural_v0.0006 neurosymbolic probe 1 (2000 steps, seed 12345)

Neural attention pointer -> symbolic executor: output token = input[argmax attention key].

| variant | neural L3 | neural L4 | L3 copy pointer heads (exactBody ptrTok toks) | L4 copy pointer | L3 reverse pointer | wall s |
|---|---|---|---|---|---|---|
| base | `((8 32 32) 141)` | `((0 33 160) 827737)` | `((8 24 24) (2 17 24))` | `((0 34 128) (2 66 128))` | `((2 12 24) (1 10 24))` | 37.54 |
| ste | `((0 12 32) 58957)` | `((0 10 160) 357054)` | `((0 2 24) (0 2 24))` | `((0 16 128) (0 16 128))` | `((0 0 24) (0 2 24))` | 39.99 |
| content | `((0 13 32) 93398)` | `((0 41 160) 153176)` | `((0 5 24) (0 1 24))` | `((0 26 128) (0 6 128))` | `((0 5 24) (0 9 24))` | 38.48 |
| rel | `((0 15 32) 65598)` | `((0 46 160) 132876)` | `((0 2 24) (0 0 24))` | `((0 16 128) (0 0 128))` | `((0 2 24) (0 0 24))` | 38.63 |

## Offset-program probe (trained checkpoint checkpoints/copy_l3.model)
`ns-offset-program-example` / `ns-eval-offset-all` in `src/neural/neurosym.l`:
extract one pointer from head h at the first target-prediction position (SEP query),
infer `offset = start - pointer`, then execute a symbolic copy program
`output[j] = input[start+j-offset]` for all body positions.

Observed on the saved Copy L3 checkpoint (3500-step baseline):
- head0: L3 body exact **8/8** (24/24 ptr tokens), inferred offset **3** for every
  held-out example; L4 OOD body exact **0/32** (0/128 tokens), inferred offset
  stays **3** for every example (needed offset for L4 is 4).
- head1: L3 body exact 0/8 (24 tokens? corr 0? observed `(0 0 24 (1 ...))`),
  offset 1; L4 0/32.
This shows the head has learned a fixed relative offset constant, and the symbolic
executor faithfully runs the learned program; the failure is the length-dependent
offset value, not symbolic execution noise. Next mechanism target: length-invariant
offset inference (e.g., infer offset from SEP/source marker or content-key binding)
and pair with DLM content-key basis-cell routing.
