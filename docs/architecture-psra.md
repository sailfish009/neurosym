# Architecture note: Proof-State Relational Attention (PSRA)

Empirical contrast in v0.0073: a flat literal-token inductive attention
encoder vs a typed relational proof-state encoder with exact symbolic
unification/arity masks and binding-slot channels, same Q16 linear
readout and training budget.

## Transformer inductive core (observed baseline)

- flat sequence of literal tokens;
- content/similarity attention over the whole sequence;
- learned token embeddings tied to training vocabulary (unseen renamed
  symbols have no trained representation);
- feed-forward readout over pooled context.

On the finite-Horn next-subgoal task this reaches top1 0.50 on in-vocab
held-out groups and 0.13 on symbol-renamed OOD groups.

## Proposed deductive structure (PSRA)

Similar to transformer:
- attention-style weighted mixing over proof-state tokens;
- token/slot embeddings, residual channels, Q16 arithmetic/linear readout;
- trainable weights under a fixed parameter budget.

Different from transformer:
1. **Typed proof tokens**: goal, rule head, body atoms, candidate atom,
   argument slots; embeddings use role/position/arity/binding categories,
   not literal symbol IDs, so renamed predicates/constants/variables map
   to the same representation.
2. **Hard symbolic unification mask**: the kernel/type checker supplies
   compatibility masks (predicate/arity match, bound-variable equality,
   unbound-variable wildcard); attention/message passing operates on the
   allowed proof-state relations.
3. **Binding equality channels**: variable-binding identity and repeated
   argument patterns are explicit token/channel features, separate from
   content similarity.
4. **Residual role pooling**: candidate-slot representation retains its
   structural role/binding features through residual paths, avoiding
   loss of exact binding information in a soft summary vector.
5. **Readout + kernel gate**: Q16 linear/perceptron readout ranks
   candidate steps; in a full DLM integration the kernel proof checker
   would verify every proposed step (proposal only, no statistical truth).

## v0.0073 controlled ablation

Task: finite Horn rule-next-subgoal selection (arity 2/3, 8 candidates
per state; 100 train groups; 30 in-vocab + 30 symbol-renamed held-out
groups; OOV literals map to zero token features for flat baseline).

| arm | in-vocab top1 | renamed top1 |
|---|---|---|
| flat trained | 0.50 | 0.13 |
| PSRA trained | **1.00** | **1.00** |
| flat untrained | 0.10 | 0.13 |
| PSRA untrained | 0.10 | 0.13 |
| flat shuffled | 0.03 | 0.07 |
| PSRA shuffled | 0.00 | 0.00 |
| random | 0.13 | 0.20 |

This is a small synthetic structural-OOD prototype (fixed-slot role
features + Q16 linear readout, not yet end-to-end deep attention
training); it identifies the architectural difference to test next:
**typed proof-state tokens + exact unification masks + persistent
binding identity + looped proof-depth recurrence**, with kernel-checked
proposals.
