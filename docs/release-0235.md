# FINAL REPORT — Ralph loop `dlm-s1-weight-experience-expansion` (v0231–v0235)

Expanded local LLM-weight theory corpus → canonical theory store with provenance/holdout/event retraction → DLM v0.0902 native Maru S1 weight-experience table bridge → unified v0209 store/event integration as tentative `s1_weight_experience` → controlled transfer evaluation on retrieval, weight claims, interpretation, planning → final read-only audit.

## Version ledger
| version | gate | checks | embedded manifest |
|---|---|---:|---|
| neurosym_v0.0231 | PASS | 16 | `08eac5cb1f6f54cd2cc7b957365f013256387be2e52e1ac23173732afc0fb727` |
| neurosym_v0.0232 | PASS | 21 | `3e28ccee82491aea2b973a176117642a4c977d8576b98e99fbd3beccf973c2d8` |
| neurosym_v0.0233 | PASS | 20 | `d3190a038f6663b54dd2f919473c160c9339d5a3dc07f4c2cb55865ba3c9dfd8` |
| neurosym_v0.0234 | PASS | 27 | `df66a3a81a94f2b093c1f4b26d3a39f29f20355504c361d78fc8f0c6c9b5200d` |
| neurosym_v0.0235 final audit | PASS | 17 | `121cae9d927dce224571ea63b1a97f664dd5c150247aa49481ba1c7b6e306c63` |

## Findings
- **v0231 expanded theory store**: 14 local theory/reading sources → 8,717 raw spans → 7,904 dedup groups (457 merged groups, 813 dup spans), train 6,319 / holdout 1,585 (16.8× raw spans vs v0221 520); span lineage/SHA/line verified; event chain 6,319 → 8,883 (retract `notes-a` 2,564 sole-source; active 3,755) → 11,447 (active 6,319), tamper rejected seq1; host event log only, local notes not peer-reviewed paper/web corpus.
- **v0232 DLM v0.0902 bridge**: v0.0901→v0.0902 core byte-identical; only new files `src/dlm/s1_weight_experience_0232.l`, `tools/s1_weight_experience_0232.sh`; metadata table 216 rows × 8 cols SHA `b25a42c1441c70a5e7c4301e0a89abeb7f4e635751dc619112bdd39be8a4ff9f`; native Maru :s1wxverify ok n216 unique216 bad0 scalar8..7633 table_match1; load/status/query 4 host-matched + missing; negative tests wrong-SHA/scalar0/malformed-source-SHA/dup-ID all rejected; no raw float vectors in table.
- **v0233 unified S1 weight experience**: v0209 5,857 records/6,055 events + 216 `s1_weight_experience` records = 6,073 records; event stages 6,271 active6,073 hash `28a58362bfefdcc5b67247c35d779e1c9d43a9338da7ab51731ba8ee74666e6b`; retract 6,487 active5,857 retracted216 hash `d26fdc81f38e1888cde9b70b0a8a0208be57754f4877d67d3745988c3a6912ca`; reinstate 6,703 active6,073 hash `e48828328c268f89406ab165355248a5c8faee44312c9dba898d22cf52b09021`; source revalidation 216→0→216; tamper event101 rejected; unified lookup/pack/table/latent 216/216; native v0.0902 all-216 query match.
- **v0234 transfer evaluation**: 1,510 expanded-holdout cloze probes: expanded theory top1 1035/1510 (0.68543), top5 1.0; baseline 5doc top1 189 (0.125166), top5 0.700662, abstain 452; random token control top1 956 (0.633113) — weak control gap +.0523; removed abstains 1510; expanded+weight-experience top1 1035 (no change); old 100 probes expanded/baseline 62/62 (no change); all false_proof 0.
- **v0234 weight claims/interpretation/planning**: 250 weight claims with experience exact 250/250, verdicts {'abstain': 50, 'contradicted': 100, 'supported': 100}, S1 citations 200/200, fp 0; without experience exact 50/250 (unsupported only; all abstain), citations 0; artifact interpretation 80 exact both, theory link rate 0.2375→0.6625, weight interpretation with experience exact 80/80 vs without 20/80, fp 0; planning 5 gaps valid 5/5 & 5/5, abstain 1, theory link .8 both (no planning gain); native weight-interp citations 60/60 match.

## Honest negatives / limits
- S1 weight experiences are tentative evidence/experience records with metadata, scalar weights, and SHA-256 digests only; they are never axioms and contain no raw float vectors. Native Maru verifies table format/count/uniqueness/positive scalar/source-model-config binding/table SHA, not float32 semantics.
- v0232/v0233 latent32/scalar mappings are deterministic approximations inherited from v0226; source retraction/revalidation is simulated by model-hash change with original S1/theory files untouched. v0231 theory corpus is broad local notes, not a peer-reviewed paper/web corpus; dedup is normalized-text only; event chain is host-side in v0231.
- v0234 weight experience yields availability/coverage and citation gains on weight-specific claims/interpretation, not general reasoning or Turing improvement. Expanded theory gives strong new-probe retrieval gain but only weak advantage over destructive random control (+.0523) and no change on old 100 probes; theory link rate improves for artifact interpretation (.2375→.6625) but not weight claims (1.0 both) or planning (.8 both); local planning retained prior v0224 action outcomes read-only.
- v0235 audit is read-only over preserved artifacts (no training/LLM/Lean/Maru calls); false_proof=0 throughout; theoretical claims remain scoped to structural/computational gates.

## Exact monitor-rerunnable final verification
- Working directory: `/research`
- Environment variables: none required (read-only artifact audit; Python stdlib; no API/LLM/Lean/Maru calls)
- Command: `cd /research && bash /research/dlm_s1_weight_experience_final_verify.sh` (calls `cd /research/neurosym_v0.0235 && bash verify.sh`)
- Expected output: `G-DLM-S1-WEIGHT-EXPERIENCE-FINAL-0235 PASS`, `NS0235-S1-WEIGHT-EXPERIENCE-FINAL-ALL-PASS`, `NS235 checks 17 / 17 fails []`
- Preserved artifacts: `/research/neurosym_v0.0231`..`v0.0235`; per-version roots `/research/dlm_s1_weight_experience_0231..0234_{report.txt,manifest.json}`, `/research/dlm_s1_weight_experience_FINAL_REPORT.txt`, `/research/dlm_s1_weight_experience_final_manifest.json`, `/research/dlm_s1_weight_experience_final_verify.sh`; DLM `/research/dlm_v0.0897`..`v0.0902`; Maru `/research/maru_v0.0071`; S1 `/research/Superintelligence-1/` + `/research/models/Superintelligence-1/`; pack `/research/models/DLM_s1_vectors_0207/vector_pack_0207.npz`; theory sources under `/research/learn/`, `/research/BACKUP/`, `/research/deductive_transformer{,2}.txt`.
- Pilot disclosure: dry-run fixed v0233 tentative-tier check (base store has non-tentative records; weight records remain tentative), v0234 honest-limit wording matcher, and own prereg ordering; no thresholds lowered after final.
