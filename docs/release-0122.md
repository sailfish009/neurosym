# neurosym v0.0122 — Turing-style dialogue memory response-ranking training + VeIR language bridge

Base lineage copied from `neurosym_v0.0121`; reference untouched. Pure Python stdlib CPU + `maru_v0.0034` VeIR Language Dialect v0.

## Task / model

- Multi-turn memory episodes: two turns write slots `food/drink/media/activity` values (including overwrite/correction same-slot), final question asks a slot via paraphrased wording. Candidate responses: latest correct value, stale value, other-slot value, generic deflection.
- Stateful candidate MLP (19 features: lexical query cues, query-slot one-hot, is_generic, slot_match, value_latest, value_stale, value_other, recency, overwrite flag, history slot mask; 16 hidden; 5 seeds 12201..12205) trained on 400 episodes, evaluated on 200 OOD episodes (unseen templates, values, overwrite combinations).
- Kernel gate: only responses matching independent memory oracle are accepted; raw wrong selections count as failure; unsound accepted must be 0.
- Controls: flat_mlp (memory/stale/recency/history features zeroed), frozen untrained net, random.
- Maru bridge: 8 sample turns passed to `maru_v0.0034` `ln-parse-tokens`/`ln-check-frame`/`ln-emit`; verify `lnverify|ok` and `cert=cert-ok`.

## Gate `G-NS-TURING-MEMORY-POLICY-0122`: 9/9 PASS

Command `./verify.sh` (~15 s). Prereg `00-prereg-0122.sh`; manifest `979a9295b265b0add27898f1a63ee5f6314de31b55d14568124a7a396102c527`; suite `NS0122-TRANSFORMER-ALL-PASS`.

- Stateful main raw response accuracy **1.000**, overwrite accuracy **1.000**, stale-selected **0.000**, kernel-gated unsound **0**.
- Controls: flat_mlp **0.520**, frozen **0.415**, random **0.253**.
- Maru VeIR language bridge: 8/8 frame checks and response certificates `cert-ok`.
- Deterministic replay and manifest hashes pass.

## Interpretation/limits

The training experiment isolates a concrete Turing-relevant failure mode: multi-turn slot memory with overwrite/correction and paraphrase queries. Stateful memory features enable exact response ranking; removing memory features drops accuracy to near chance on stale-vs-latest decisions, and the 8-turn language frame bridge verifies frames/actions through VeIR Language Dialect v0.

Limits: synthetic templates/candidate sets, small feature-based MLP, no open-domain generative content; not yet integrated into DLM grammar/Turing harness or evaluated with fresh LLM judge.
