# NeuroSym v0.0235 - final audit of the S1 weight-experience expansion

NeuroSym is the empirical evidence and transfer-evaluation track paired with
the native Maru DLM stack. The current release line covers
`dlm-s1-weight-experience-expansion` (`neurosym_v0.0231` through `v0.0235`):
expanded local theory corpus, canonical theory store with provenance/holdout
and event retraction, DLM v0.0902 native S1 weight-experience bridge, unified
v0209 store/event integration, controlled transfer evaluation, and a final
read-only artifact audit.

- Current version: `/research/neurosym_v0.0235`
- Gate: `G-DLM-S1-WEIGHT-EXPERIENCE-FINAL-0235`
- Suite: `NS0235-S1-WEIGHT-EXPERIENCE-FINAL-ALL-PASS`
- Audit result: **17/17 checks PASS**
- Exact monitor command:
  `cd /research && bash /research/dlm_s1_weight_experience_final_verify.sh`
- Runtime for the final audit: read-only artifact audit, Python standard
  library only; no training, LLM, Lean, or Maru calls; no special environment
  variables.

## Latest state (v0.0235 final read-only audit)

`v0.0235` independently verifies the preserved artifacts of v0.0231-v0.0234:

- Preregistration hashes, manifest self/source/dataset hashes, root copies,
  stored gates/suites, and exact check counts `16/21/20/27`.
- v0.0231: 14 source hashes, 6,319 train and 1,585 holdout records, span SHA
  and lineage, three event chains `(6,319 / 8,883 / 11,447 events; active
  6,319 / 3,755 / 6,319; retracted 0 / 2,564 / 0)`, and stage hashes.
- v0.0232: 216-row table SHA
  `b25a42c1441c70a5e7c4301e0a89abeb7f4e635751dc619112bdd39be8a4ff9f`,
  native verify/load/query/negative result records, DLM v0.0902 core
  identical to v0.0901 plus two bridge files only, and Python-free wrapper
  and verifier checks.
- v0.0233: 6,073 records including 216 tentative `s1_weight_experience`
  records; three event chains `(6,271 / 6,487 / 6,703 events; active
  6,073 / 5,857 / 6,073; retracted 0 / 216 / 0)`; source revalidation
  `216 -> 0 -> 216`; tamper rejection at event 101; resolution `216/216`;
  native all-216 query trace hash.
- v0.0234: exact transfer metrics and controls for 1,510 expanded-holdout
  cloze probes, 250 weight claims, 80 interpretation queries, 5 planning
  gaps, and native 60/60 weight-interpretation citations.
- Prior v0221-v0225/v0230 artifacts, S1/pack/v0226/v0229 immutability,
  frozen DLM v0897-v0902 anchors/core/bridge preservation, Python-free DLM
  boundary, no weights in experiment trees, honest limits/pilot disclosures,
  and deterministic audit replay.

Expected monitor output:

```text
G-DLM-S1-WEIGHT-EXPERIENCE-FINAL-0235 PASS
NS0235-S1-WEIGHT-EXPERIENCE-FINAL-ALL-PASS
NS235 checks 17 / 17 fails []
```

## Version line (v0.0231-v0.0235)

| version | gate | checks | manifest SHA-256 |
|---|---|---:|---|
| neurosym_v0.0231 | `G-DLM-WEIGHT-THEORY-EXPANDED-0231` | 16 | `08eac5cb1f6f54cd2cc7b957365f013256387be2e52e1ac23173732afc0fb727` |
| neurosym_v0.0232 | `G-DLM-S1-WEIGHT-EXPERIENCE-BRIDGE-0232` | 21 | `3e28ccee82491aea2b973a176117642a4c977d8576b98e99fbd3beccf973c2d8` |
| neurosym_v0.0233 | `G-DLM-S1-WEIGHT-EXPERIENCE-STORE-0233` | 20 | `d3190a038f6663b54dd2f919473c160c9339d5a3dc07f4c2cb55865ba3c9dfd8` |
| neurosym_v0.0234 | `G-DLM-S1-WEIGHT-EXPERIENCE-TRANSFER-0234` | 27 | `df66a3a81a94f2b093c1f4b26d3a39f29f20355504c361d78fc8f0c6c9b5200d` |
| neurosym_v0.0235 | `G-DLM-S1-WEIGHT-EXPERIENCE-FINAL-0235` | 17 | `121cae9d927dce224571ea63b1a97f664dd5c150247aa49481ba1c7b6e306c63` |

### v0.0231 - expanded local theory corpus and canonical store

- 14 local theory/reading sources (expanded from the prior 5-document
  corpus): Reading-List, notes-a/b, recognizing-patterns-notes,
  version-one/notes, BACKUP analysis files, and EML/DLM analysis documents.
- 8,717 raw spans; 7,904 deduplicated groups (457 merged groups, 813
  duplicate spans); train 6,319 / holdout 1,585; 16.8x raw-span scale
  relative to v0.0221 (520).
- Span lineage/SHA/line checks pass; tentative tier; latent32 normalized.
- Event chains: initial 6,319 promote; retract sole-source `notes-a`
  records (2,564) leaving active 3,755 / retracted 2,564; reinstate active
  6,319; tamper rejected at sequence 1.
- Outputs: `data/theory_store_0231.json`, `theory_sources_0231.json`,
  `theory_records_0231.jsonl`, `theory_holdout_0231.jsonl`,
  `theory_index_0231.json`, and event files under `data/`.

### v0.0232 - DLM v0.0902 native Maru bridge

- DLM `/research/BACKUP/dlm_v0.0902` is copied from frozen v0.0901; all existing
  files are byte-identical and only two bridge files are added:
  `src/dlm/s1_weight_experience_0232.l` and
  `tools/s1_weight_experience_0232.sh`.
- Native commands: `:s1wxverify`, `:s1wxload`, `:s1wxstatus`,
  `:s1wxquery`, `:s1wxreset`.
- Metadata table `data/s1_weight_experience_0232.tsv`: 216 records x 8
  columns (`record_id`, `vector_id`, `vector_type`, `scalar_weight`,
  `source_sha`, `latent_sha`, `model_sha`, `config_sha`); scalar range
  8..7633; no raw vector or latent values in the table.
- Native verify output: `ok|n=216|unique=216|bad=0|scalar_min=8|`
  `scalar_max=7633|table_match=1`; query parity for head/neuron/token/final
  records and missing-record handling pass.
- Negative tests reject wrong table SHA, scalar zero, malformed source SHA,
  and duplicate record ID.

### v0.0233 - unified store and event integration

- Base v0209 unified store: 5,857 records / 6,055 events; added 216
  `s1_weight_experience` records from v0226 DLM weights with provenance,
  source vector SHA, latent digest, model/config hash, and tentative tier;
  combined total 6,073 records.
- Event stage hashes:
  - initial 6,271 events, active 6,073:
    `28a58362bfefdcc5b67247c35d779e1c9d43a9338da7ab51731ba8ee74666e6b`
  - retract 6,487 events, active 5,857 / retracted 216:
    `d26fdc81f38e1888cde9b70b0a8a0208be57754f4877d67d3745988c3a6912ca`
  - reinstate 6,703 events, active 6,073:
    `e48828328c268f89406ab165355248a5c8faee44312c9dba898d22cf52b09021`
- Source revalidation: valid `216 -> 0 -> 216`; active/retracted sets exact;
  tamper rejected at event 101.
- Resolution `216/216` for unified lookup, source pack SHA, native v0232
  table digest, and latent32 normalization; native DLM v0.0902 loads and all
  216 `:s1wxquery` outputs match the host.

### v0.0234 - transfer evaluation

- Expanded theory versus baseline 5-document theory on 1,510 generic cloze
  probes from the v0.0231 holdout:
  - expanded top1 `1035/1510` (`0.68543`), top5 `1.0`;
  - baseline top1 `189/1510` (`0.125166`), top5 `0.700662`, abstain `452`;
  - random token-permutation control top1 `956/1510` (`0.633113`), top5
    `1.0`; the control gap is only `+0.0523` and is reported honestly;
  - removed arm abstains `1510/1510`; expanded+weight-experience arm top1
    is unchanged; old 100 probes remain `0.62` for both expanded/baseline.
- Weight claims (250 = 100 true / 100 contradicted / 50 unsupported):
  with weight experience exact `250/250`, S1 citations `200/200`, verdicts
  `100/100/50`, `false_proof=0`; without experience exact `50/250` (all
  non-unsupported abstain), citations `0/200`.
- Interpretation (80 queries): exact `80/80` in both theory contexts;
  artifact theory-link rate `0.2375 -> 0.6625`; weight interpretation with
  experience exact `80/80` and S1 citations `60/60`, without experience
  exact `20/80`, citations `0/60`; theory link rate `1.0` in both contexts.
- Planning (5 gaps): both baseline/expanded valid `5/5`, abstain 1, S1
  citations `8/8`, theory-linked plans `4/5` (`0.8`), deterministic; no
  planning link gain between baseline and expanded.
- Native DLM v0.0902 weight-interpretation citations match `60/60`.

## Layout and artifacts

- `neurosym_v0.0235/README.md` - this README.
- `neurosym_v0.0235/verify.sh` - final audit wrapper.
- `neurosym_v0.0235/tools/final_audit_0235.py` - read-only final audit.
- `neurosym_v0.0235/data/final_s1_weight_experience_audit_0235.json` -
  audit dataset snapshot.
- `neurosym_v0.0235/out/s1_weight_experience_final_0235_verify.txt` -
  verification output.
- `neurosym_v0.0235/out/s1_weight_experience_final_audit_0235.json` -
  audit checks and observed summary.
- `neurosym_v0.0235/out/s1_weight_experience_final_manifest_0235.json` -
  manifest with artifact checkpoints.
- `neurosym_v0.0235/docs/release-0235.md` - release note.
- Upstream experiment trees: `/research/BACKUP/neurosym_v0.0231` through `v0.0234`.
- Root outputs: `/research/dlm_s1_weight_experience_FINAL_REPORT.txt`,
  `/research/dlm_s1_weight_experience_final_manifest.json`,
  `/research/dlm_s1_weight_experience_final_verify.sh`.
- Pack and model checkpoints referenced read-only:
  `/research/models/Superintelligence-1/model.safetensors`,
  `/research/models/Superintelligence-1/config.json`,
  `/research/models/DLM_s1_vectors_0207/vector_pack_0207.npz`,
  `/research/BACKUP/neurosym_v0.0226/data/dlm_weight_records_0226.jsonl`,
  `/research/BACKUP/neurosym_v0.0232/data/s1_weight_experience_0232.tsv`.

## Verification

```bash
cd /research && bash /research/dlm_s1_weight_experience_final_verify.sh
```

Equivalent direct command:

```bash
cd /research/neurosym_v0.0235 && bash verify.sh
```

Working directory: `/research`. No special environment variables; the audit
uses Python stdlib only and is read-only over preserved artifacts. Expected
output: `G-DLM-S1-WEIGHT-EXPERIENCE-FINAL-0235 PASS`,
`NS0235-S1-WEIGHT-EXPERIENCE-FINAL-ALL-PASS`,
`NS235 checks 17 / 17 fails []`.

## Honest limits

- S1 weight experiences are tentative evidence/experience records with
  metadata, scalar weights, and SHA-256 digests only. They are never axioms
  and contain no raw float vectors. Native Maru verifies table format,
  count, uniqueness, positive scalar, source/model/config binding, and table
  SHA, not float32 semantics.
- v0.0232/v0.0233 latent32/scalar mappings are deterministic approximations
  inherited from v0.0226. Source retraction/revalidation is simulated by
  model-hash change while original S1 and theory files remain untouched.
- The v0.0231 theory corpus is broad local notes and analysis files, not a
  peer-reviewed paper or web corpus; deduplication is normalized-text only;
  the v0.0231 event chain is host-side.
- v0.0234 weight experience yields availability/coverage and citation gains
  on weight-specific claims and interpretation, not general reasoning or
  Turing improvement. Expanded theory gives strong new-probe retrieval gain
  but only a weak advantage over the destructive random control (`+0.0523`)
  and no gain on the old 100 probes; theory-link rate improves for artifact
  interpretation but not weight claims or planning.
- v0.0235 is a read-only artifact audit: no training, LLM, Lean, or Maru
  calls; `false_proof=0` throughout; claims remain scoped to the recorded
  structural and computational gates.
- Pilot disclosure from the experiment line: dry-run fixes covered v0233
  tentative-tier checking, v0234 honest-limit wording matching, report
  wording, and prereg ordering; no thresholds were lowered after final runs.


## Source code layout

The latest source is bundled under `src/`:

- `src/neurosym/*.l` - 14 retained native Maru Lisp kernel sources (latest
  `neurosym_v0.0145` source set, also matching `/research/neurosym` HEAD).
- `src/tools/*.py` - Python implementation/experiment sources from
  `neurosym_v0.0231` through `v0.0235`.
- `src/SOURCE_MANIFEST.json` - source origin paths, versions, and SHA-256.
- `src/README.md` - English source bundle notes.

The versioned historical experiment trees and scripts are preserved verbatim
under `/research/BACKUP/neurosym_v0.0231` through `v0.0234`.
