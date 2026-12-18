#!/usr/bin/env bash
# Full v0.0003 training reproduction: Dyck-2 next-token LM + arithmetic.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p out checkpoints
source tools/maru_env.sh
(time timeout 420 "$MARU" $FILES tests/support.l tests/train_dkl_save.l > out/train_dkl.txt 2>&1) &
P1=$!
(time timeout 420 "$MARU" $FILES tests/support.l tests/train_ar_save.l > out/train_ar.txt 2>&1) &
P2=$!
wait $P1 $P2
grep -qF '@@DKL-EVAL (0 5 23 35)@@' out/train_dkl.txt || { echo "TRAIN-V3 FAIL DKL eval"; cat out/train_dkl.txt; exit 1; }
grep -qF '@@DKL-LOSS 38054@@' out/train_dkl.txt || { echo "TRAIN-V3 FAIL DKL loss"; cat out/train_dkl.txt; exit 1; }
grep -qF '@@DKL-RELOAD-EVAL (0 5 23 35)@@' out/train_dkl.txt || { echo "TRAIN-V3 FAIL DKL reload"; cat out/train_dkl.txt; exit 1; }
grep -qF '@@AR-EVAL (5 8 21 24)@@' out/train_ar.txt || { echo "TRAIN-V3 FAIL AR eval"; cat out/train_ar.txt; exit 1; }
grep -qF '@@AR-LOSS 42044@@' out/train_ar.txt || { echo "TRAIN-V3 FAIL AR loss"; cat out/train_ar.txt; exit 1; }
grep -qF '@@AR-RELOAD-EVAL (5 8 21 24)@@' out/train_ar.txt || { echo "TRAIN-V3 FAIL AR reload"; cat out/train_ar.txt; exit 1; }
echo "G-TF-V3-TRAIN PASS (Dyck-2 LM held-out token 23/35 loss38054; arithmetic exact5/8 token21/24 loss42044; reload exact)"
