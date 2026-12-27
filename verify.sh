#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
OUT=out; mkdir -p "$OUT"
python3 tools/run_turing_memory_policy_bench.py > "$OUT/turing_memory_policy_0122_verify.txt" 2>&1 || { echo "G-NS-TURING-MEMORY-POLICY-0122 FAIL"; cat "$OUT/turing_memory_policy_0122_verify.txt"; exit 1; }
grep -qF "G-NS-TURING-MEMORY-POLICY-0122 PASS" "$OUT/turing_memory_policy_0122_verify.txt" || { echo "G-NS-TURING-MEMORY-POLICY-0122 FAIL (gate)"; cat "$OUT/turing_memory_policy_0122_verify.txt"; exit 1; }
echo "G-NS-TURING-MEMORY-POLICY-0122 PASS"
echo "NS0122-TRANSFORMER-ALL-PASS"
