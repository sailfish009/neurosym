#!/usr/bin/env bash
# Full CPU training reproduction (Copy + Reverse, length 3, Q16 Adam, D8 L1).
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p out checkpoints
source tools/maru_env.sh
run_bg() {
  local name="$1" script="$2"
  ( timeout 420 "$MARU" $FILES tests/support.l "$script" > "out/$name.txt" 2>&1 ) &
}
run_bg train_copy tests/train_copy_save.l
run_bg train_reverse tests/train_reverse_save.l
wait
for pair in "train_copy:copy" "train_reverse:reverse"; do
  f="out/${pair%%:*}.txt"; k="${pair##*:}"
  grep -qF '@@TR-EVAL (8 32 32)@@' "$f" || { echo "TRAIN FAIL $k eval"; cat "$f"; exit 1; }
  grep -qF '@@TR-RELOAD-EVAL (8 32 32)@@' "$f" || { echo "TRAIN FAIL $k reload"; cat "$f"; exit 1; }
  grep -qF '@@TR-SAVE 1@@' "$f" || { echo "TRAIN FAIL $k save"; cat "$f"; exit 1; }
done
grep -qF '@@TR-LOSS 154@@' out/train_copy.txt || { echo "TRAIN FAIL copy loss"; cat out/train_copy.txt; exit 1; }
grep -qF '@@TR-LOSS 225@@' out/train_reverse.txt || { echo "TRAIN FAIL reverse loss"; cat out/train_reverse.txt; exit 1; }
echo "G-TF-TRAIN-PASS (Copy/Reverse len3 held-out 8/8 exact, token 32/32, checkpoints reload)"
