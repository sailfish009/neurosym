# NeuroSym v0.0235 source bundle

This directory collects the latest NeuroSym source files in the current
release tree:

- `src/neurosym/*.l` - the 14 latest native Maru Lisp kernel sources retained
  from `neurosym_v0.0145` (also matching the `/research/neurosym` git HEAD):
  `bara_q16.l`, `dlm_proof_bridge.l`, `hanoi_kernel.l`,
  `hanoi_rule110_kernel.l`, `horn_cond_kernel.l`, `horn_kernel.l`,
  `horn_q16.l`, `horn_solver.l`, `lattice_action_q16.l`, `lattice_q16.l`,
  `lrtm_q16.l`, `maru_rerank.l`, `role_gate.l`, `temporal_q16.l`.
- `src/tools/*.py` - the Python experiment/implementation sources from the
  latest v0.0231-v0.0235 line:
  `build_theory_store_0231.py`,
  `build_s1_weight_experience_bridge_0232.py`,
  `integrate_s1_weight_experience_0233.py`,
  `evaluate_transfer_0234.py`, and `final_audit_0235.py`.
- `SOURCE_MANIFEST.json` - paths, origins, versions, and SHA-256 hashes.

The historical experiment scripts retain their original historical path
assumptions and are preserved verbatim as source artifacts. The active final
audit entrypoint for v0.0235 remains `tools/final_audit_0235.py` and
`verify.sh` at the tree root; the preserved experiment versions live under
`/research/BACKUP/neurosym_v0.0231` through `v0.0234`.
