# neurosym v0.0122

Latest experiment: Turing-style dialogue memory response-ranking training
with a stateful candidate MLP, kernel-gated selection, overwrite/paraphrase
OOD evaluation, and a Maru VeIR Language Dialect frame/certificate bridge.
Pure Python stdlib CPU + `maru_v0.0034`; reference `neurosym_v0.0121`
untouched.

## Latest result (v0.0122)

- Task: multi-turn episodes write `food/drink/media/activity` slots
  (including same-slot overwrite/correction); a paraphrased question asks a
  slot; candidate responses are latest correct value, stale value,
  other-slot value, or generic deflection.
- Model: 19-feature stateful candidate MLP (lexical query cues, query-slot
  one-hot, is_generic, slot_match, value_latest, value_stale, value_other,
  recency, overwrite flag, history mask; 16 hidden; 5 seeds
  12201..12205); 400 train / 200 OOD test episodes.
- Kernel gate: only responses matching the independent memory oracle are
  accepted; raw wrong selections count as failures; unsound accepted = 0.
- Results:
  - stateful main raw accuracy **1.000**, overwrite accuracy **1.000**,
    stale-selected **0.000**, kernel-gated unsound **0**;
  - flat_mlp **0.520**, frozen **0.415**, random **0.253**;
  - Maru `veir-lang` bridge: 8/8 turns pass `ln-check-frame` and response
    certificate `cert-ok`.
- Gate `G-NS-TURING-MEMORY-POLICY-0122` **9/9 PASS**; suite
  `NS0122-TRANSFORMER-ALL-PASS`; manifest
  `979a9295b265b0add27898f1a63ee5f6314de31b55d14568124a7a396102c527`.
- Verify: `cd /research/neurosym_v0.0122 && ./verify.sh` (~15 s).
- Details: `docs/release-0122.md`, `00-prereg-0122.sh`.

## Recent lineage

- **v0.0121**: E-graph equality saturation with congruence closure,
  min-size extraction, trusted rewrite-trace verification and Maru VeIR
  original/extracted run/certificate bridge. Gate `G-NS-EGRAPH-REWRITE-0121`
  11/11 PASS; semantic equivalence 1.000, unsound 0, reduction 0.3441.
- **v0.0120**: iterative neural rewrite planner over VeIR arithmetic
  expressions with kernel-validated loop; gate
  `G-NS-VEIR-REWRITE-ITER-0120` 11/11 PASS; reduction 0.2947 vs random
  0.2034 and v0.0119 greedy 0.2024.
- **v0.0119**: kernel-gated VeIR rewrite-rule proposer; exposed and fixed
  trusted `sub-zero -> rhs_zero` and trusted-only rewrite matching in
  `maru_v0.0032`; gate `G-NS-VEIR-REWRITE-0119` 10/10 PASS.
- **v0.0116-v0.0118**: cell-level temporal LIF (leak, synaptic delay,
  refractory, inhibition, local eligibility/homeostasis), temporal-only
  Q16/Maru port, and ordered-premise temporal task.
- **v0.0114-v0.0115**: Q16 working-memory slot binding with overwrite
  corrections and Q16 no-repeat action policy.
- **v0.0107-v0.0113**: kernel-feedback eligibility binding, relational
  join lattice closure, learned common-successor join, learned negation
  gate, multi-variable depth composition, and combined negation+depth.
- All experiments retain per-version `00-prereg-*.sh`, `docs/release-*.md`,
  `verify.sh`, audit/manifest JSON under `out/`, and untouched reference
  trees.

## Runtime / requirements

- Pure Python stdlib CPU for neural/rewrite experiments; no torch, NumPy,
  or GPU.
- Latest Maru VeIR runtime used by bridges: `/research/maru_v0.0034`
  (`veir-ir.l`, `veir-meta.l`, `veir-lang.l`).
- Reference trees are not modified; each version copies only its own
  working tree.

## Layout

- `tools/run_turing_memory_policy_bench.py` - v0.0122 training/eval gate;
- `tools/run_egraph_rewrite_bench.py` - v0.0121 E-graph gate;
- `tools/run_veir_iter_rewrite_bench.py` - v0.0120 iterative planner gate;
- earlier `tools/run_*_bench.py` retained from copied lineage;
- `src/neurosym/` - Maru Lisp Q16/kernel sources retained from lineage;
- `data/` - per-version task/config JSON/lisp data;
- `docs/release-0122.md` - latest release details;
- `verify.sh` - latest v0.0122 gate entrypoint.

## Limits

- v0.0122 is a synthetic template/candidate-set memory ranking experiment;
  no open-domain generative content and no DLM grammar-profile integration
  yet.
- E-graph v0.0121 covers local arithmetic reductions, not AC
  associativity/commutativity/distributivity or Knuth-Bendix completion.
- Neural rewrite planners are greedy/local applicability scorers; no
  learned global rewrite-order/value search yet.
- Maru language bridge validates frames/certificates but is not yet a full
  natural-language understanding pipeline.
