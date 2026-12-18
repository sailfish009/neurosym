# Transformer mechanisms vs DLM deductive basis/cells — analysis note

Scope: compare the Maru-native Q16 transformer in `transformer_v0.0001..0003`
with the DLM deductive-learning line in `/research/dlm_v0.0560`. This note
separates verified gate facts, measured observations, and design hypotheses.

## 1. Verified implementation facts (code/gates)

Transformer (`transformer_v0.0003`):
- Causal decoder forward with per-layer/per-head attention cache:
  `src/neural/model.l:68` (`tf-forward-cache`).
- Manual Q16 reverse-mode autodiff (attention/softmax, residual/LN, ReLU FFN,
  embeddings, masked CE): `src/neural/backward.l:35` (`tf-bwd-layer`),
  `src/neural/backward.l:200` (`tf-backward-masked`).
- Q16 Adam with ratio clamp +/-4.0: `src/neural/backward.l:337`
  (`tf-adam-arr!`).
- Checkpoint save/load with FNV-1a/atomic rename:
  `src/neural/checkpoint.l:33` (`tf-model-save`),
  `src/neural/checkpoint.l:60` (`tf-model-load`).
- Gate evidence: `transformer_v0.0003/verify.sh` passes `VT0003-TRANSFORMER-ALL-PASS`
  with `G-TF-TENSOR`, `G-TF-FORWARD`, `G-TF-GRAD` (finite-diff max error 392 Q16,
  tolerance 1024), `G-TF-PREV-TOKEN`, `G-TF-CHECKPOINT`, `G-TF-TRAIN-DET`,
  `G-TF-EVAL`, `G-TF-ABLATE`, `G-TF-CPU`, `G-TF-TRAIN-TIMING`, `G-TF-V3-DATA`,
  `G-TF-V3-EVAL`.

DLM (`dlm_v0.0560`):
- `admit-rule` requires a certificate from `certify-warrant`, rejects vacuous,
  counterexample, or uncertified candidates: `src/agent/agent.l:258`.
- Warrants are keyed by rule content, with stale reason computed from the
  leftover theory closure and cascade withdrawal: `src/agent/agent.l:145`,
  `src/agent/agent.l:198`, `src/agent/agent.l:238`, `src/agent/agent.l:247`.
- Retraction removes rules by predicate and filters admitted entries:
  `src/agent/agent.l:281`.
- Packed cell weights are updated only by discrete kernel verdict:
  `src/dlm/packed_search.l:65` (`pcell-verdict!` adds +1/-1 Q16 per verdict).
- Conditional 3D template routing exists as a fixed-template VCELL arena:
  `src/dlm/cond_routing.l:165` (`vcell-route`).
- Gate evidence in `dlm_v0.0560/verify_agent.sh`: `G-BASIS` (line 460;
  held-out 0->4, axiom 4 admitted with base warrant, counterexample rejected,
  retraction 1->0), `G-PACKED-CELLS` (line 580; 300k cells, 84 active,
  learned 12 vs static 192 vs random 204/254/108), `G-COND-ROUTING` (line 599;
  vector ID 6/6, size 4/4, noise 2/2), `G-TOPO` (line 623; 3D topology
  hypothesis rejected: Topo == Flat), and `G-UNIQUE` (line 7).

## 2. Mechanism mapping and measured observations

| Role | Transformer mechanism | DLM deductive mechanism | What was observed |
|---|---|---|---|
| Address / context | token+position embedding, causal attention | atom/fact pool, content-keyed warrants, sparse cell indexes | Zeroing position embedding collapses Copy/Reverse (held-out exact 0, token 4/32 and 5/32; `G-TF-ABLATE`). Position is necessary for ordered context routing. |
| Retrieval / routing | multi-head softmax attention over all prior positions | sparse candidate routing (`vcell-route`, indexed joins) | Trained Copy/Reverse attention rows route source content by position (copy head0 attends source positions 1/2, head1 position 3; reverse head1 attends reversed source positions). Head knockout degrades performance non-redundantly (`G-TF-ABLATE`). |
| Transformation | FFN (ReLU) + residual + LayerNorm | Horn closure (`n-close`, `p-close`), rule application, warrant dependencies | Transformer learns statistical feature transforms; DLM closure is discrete and proof-checked. No proof/warrant object exists in transformer activations. |
| Admission / truth | gradient descent on cross-entropy | `admit-rule` + `certify-warrant` certificate; counterexample rejection | Transformer weights admit no certificate; shuffled-target control lowers training loss while held-out exact stays 0/8 (`G-TF-SHUFFLED-CONTROL`). DLM rejects candidates without certificate/counterexample (`G-CERT`, `G-BASIS`). |
| Memory / cells | dense parameter arrays; checkpoint is opaque weights | packed 3D arenas with sparse active bitset/hash; `pcell-verdict!` updates Q16 weights from kernel verdicts | DLM packed cells: 300k arena, 84 active, learned 12 vs static 192 vs random 204/254/108 (`G-PACKED-CELLS`). Fixed-template 3D routing gave no topological benefit over flat (`G-TOPO` rejected). |
| Retraction / revision | requires retraining or editing weights | `retract-rule` + leftover-theory warrant staleness/cascade | DLM `G-BASIS` retracts 1->0 and replays experience; transformer has no native retraction primitive in v0.0003. |

Task observations (all Q16, D8 H2 DH4 FF16 L1 unless noted):
- Copy/Reverse length 3 reach held-out 8/8 exact, 32/32 tokens (loss 154/225).
- Copy length 4 with matched 56-train/8-heldout subset reaches 8/8 exact,
  40/40 tokens, loss Q16 1175 in 3500 clipped-Adam steps (`tests/train_copy_l4_subset.l`).
- Length-3 checkpoints fail zero-shot on length 4: exact 0/32 (copy), 0/46
  (reverse) (`G-TF-ABLATE`).
- Depth scan: Copy length 3 with 2 layers (D8 L2) did not converge in 3500
  clipped-Adam steps: held-out exact 0/8, token 8/32, loss 108,933
  (`tests/train_copy_l2.l`), while the same data/model width with 1 layer
  reaches 8/8 exact.
- Arithmetic (operands 10..17, 8 varied held-out pairs) reaches exact 5/8,
  token 21/24, loss 42,044 (`G-TF-V3-TRAIN`).
- Dyck-2 next-token LM reaches held-out token 23/35, exact 0/5, loss 38,054
  (`G-TF-V3-TRAIN`); Dyck-2 balanced classification stays at chance/ln2 plateau
  (5/10 correct, all held-out invalid predicted; documented negative result).
- Sequence scaling (D8 L1, `tools/measure_seq_scale.py`): forward ms
  21.7/36.6/91.3/259.9 and train-step ms 66.5/114.7/251.3/622.1 for sequence
  lengths 8/16/32/64. Character-level text (seq 128+, larger width) is deferred
  until native Q16 tensor kernels exist; this is a measured resource boundary.

## 3. Interpretation: what generalizes and what does not

Observations:
1. Attention learns **learned, input-dependent routing** for position-aligned
   copy/reverse and partially for digit addition. It degrades without position
   embeddings, loses performance under head knockout, and fails held-out
   generalization when labels are shuffled.
2. It does **not** expose a discrete rule/warrant/certificate. The Dyck
   classification failure (global stack/type constraint) and the 0/5 exact
   Dyck LM continuation show local next-token statistics can be learned while
   global structural validity remains unsolved at this capacity.
3. DLM's kernel-certified loop supplies properties the transformer lacks:
   explicit proof check, content-keyed warrant, counterexample rejection,
   retraction with leftover-theory cascade, and held-out-gated basis adoption.
   Its weakness in the recorded experiments is search/candidate structure
   (fixed-template 3D cells did not beat flat; topology hypothesis rejected).

## 4. Design hypotheses (not verified discoveries)

H1 (hybrid separation of concerns): use transformer-style learned attention as
a **candidate/retrieval prior**, while keeping kernel admission, certificate,
warrant, and retraction as the only truth gate. Test on the same Copy/Reverse,
Dyck, and arithmetic tasks: compare kernel-only vs attention-prior candidate
selection with held-out exact/token accuracy, admitted-rule count, and
retraction correctness; include shuffled-provenance and no-position controls.

H2 (content-keyed basis cells): define a cell by a hash of its canonical schema
(not by 3D coordinates); create cells only when `admit-rule` certifies a novel,
non-vacuous derivation; store Q16 prior weights updated only by kernel verdicts
(as in `pcell-verdict!`); attach provenance/warrant links and withdrawal state.
Coordinates/embeddings are indexing/visualization only. Falsifier: shuffled cell
keys or randomized verdict linkage must not improve held-out transfer over the
content-keyed arm.

H3 (retraction cost): measure how many gradient steps/rehearsals a transformer
needs to remove a learned association versus DLM `retract-rule`/warrant cascade.
A hybrid that only adds attention retrieval must preserve DLM's retraction
cascade and held-out warrant gate; otherwise reject the hybrid.

## 5. Limits

Tiny models (D8 L1, <= ~3k parameters), tiny synthetic datasets, Q16 fixed-point
approximation, single-example Adam training, no native Q16 tensor kernels yet,
no character-level text experiment yet. Gate passes establish implementation
correctness on these fixtures; generalization claims require independent larger
fixtures and held-out data.
