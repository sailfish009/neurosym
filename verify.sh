#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p out data
python3 tools/final_audit_0235.py > out/s1_weight_experience_final_0235_verify.txt 2>&1 || { echo "G-DLM-S1-WEIGHT-EXPERIENCE-FINAL-0235 FAIL"; cat out/s1_weight_experience_final_0235_verify.txt; exit 1; }
grep -qF "G-DLM-S1-WEIGHT-EXPERIENCE-FINAL-0235 PASS" out/s1_weight_experience_final_0235_verify.txt || { echo "G-DLM-S1-WEIGHT-EXPERIENCE-FINAL-0235 FAIL (gate)"; cat out/s1_weight_experience_final_0235_verify.txt; exit 1; }
grep -qF "NS0235-S1-WEIGHT-EXPERIENCE-FINAL-ALL-PASS" out/s1_weight_experience_final_0235_verify.txt || { echo "G-DLM-S1-WEIGHT-EXPERIENCE-FINAL-0235 FAIL (suite)"; cat out/s1_weight_experience_final_0235_verify.txt; exit 1; }
echo "G-DLM-S1-WEIGHT-EXPERIENCE-FINAL-0235 PASS"
echo "NS0235-S1-WEIGHT-EXPERIENCE-FINAL-ALL-PASS"
