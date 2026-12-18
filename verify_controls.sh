#!/usr/bin/env bash
# Mechanism controls: shuffled-target training control (800 steps, held-out fails).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p out
source tools/maru_env.sh
timeout 180 "$MARU" $FILES tests/support.l tests/train_shuf_control.l > out/shuf.txt 2>&1 || { echo "T-SHUF FAIL"; cat out/shuf.txt; exit 1; }
grep -qF '@@SC-EVAL (0 10 32)@@' out/shuf.txt || { echo "T-SHUF FAIL eval"; cat out/shuf.txt; exit 1; }
grep -qF '@@SC-LOSS 73209@@' out/shuf.txt || { echo "T-SHUF FAIL loss"; cat out/shuf.txt; exit 1; }
grep -qF '@@SC-LOG ((200 73235) (400 49931) (600 61443) (800 68450))@@' out/shuf.txt || { echo "T-SHUF FAIL log"; cat out/shuf.txt; exit 1; }
echo "G-TF-SHUFFLED-CONTROL PASS (clipped Adam: 800 steps, held-out exact 0/8, token 10/32, loss Q16 73209; deterministic shuffled mapping)"
