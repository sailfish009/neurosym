#!/usr/bin/env bash
# neurosym_v0.0007 — Maru-native Q16 transformer forward + CPU experiment gates.
set -euo pipefail
cd "$(dirname "$0")"
OUT=out; mkdir -p "$OUT"
source tools/maru_env.sh
run() { timeout 180 "$MARU" $FILES tests/support.l "$1"; }

run tests/test_tensor.l > "$OUT/tensor.txt" 2>&1 || { echo "T-TENSOR FAIL"; cat "$OUT/tensor.txt"; exit 1; }
for want in 'T-MUL 98304' 'T-DIV 6553600' 'T-EXP0 65536' 'T-SQRT 131072' \
            'T-SOFT (32768 32768)' 'T-LN (65410 -65410 65410 -65410)' \
            'T-MV (81920 65536)'; do
  grep -qF "@@$want@@" "$OUT/tensor.txt" || { echo "T-TENSOR FAIL: $want"; cat "$OUT/tensor.txt"; exit 1; }
done
echo "G-TF-TENSOR PASS (Q16 mul/div/exp/sqrt/softmax/layernorm/matvec)"

run tests/test_transformer.l > "$OUT/transformer.txt" 2>&1 || { echo "T-FWD FAIL"; cat "$OUT/transformer.txt"; exit 1; }
for want in 'TF-SHAPE (16 16)' 'TF-ARGMAX (0 3 3 3)' \
            'TF-ATT-SUM (65536 65535 65535 65534)' 'TF-MASK true' \
            'TF-DET true' 'TF-CAUSAL true' \
            'TF-LOG-PREFIX (12686 -9717 -10745 5917)'; do
  grep -qF "@@$want@@" "$OUT/transformer.txt" || { echo "T-FWD FAIL: $want"; cat "$OUT/transformer.txt"; exit 1; }
done
echo "G-TF-FORWARD PASS (Q16 1-layer 2-head causal transformer, causal mask + determinism + no future leak)"

run tests/test_grad.l > "$OUT/grad.txt" 2>&1 || { echo "T-GRAD FAIL"; cat "$OUT/grad.txt"; exit 1; }
for want in 'LN1 0' 'LN2 45426' 'LN-half -45424' 'GD-LOSS-MATCH true' 'GD-FD-OK true'; do
  grep -qF "@@$want@@" "$OUT/grad.txt" || { echo "T-GRAD FAIL: $want"; cat "$OUT/grad.txt"; exit 1; }
done
echo "G-TF-GRAD PASS ($(grep '@@GD-FD-MAX' "$OUT/grad.txt" | head -1) finite-diff matches analytic Q16 backward)"

run tests/test_prev_token.l > "$OUT/prev_token.txt" 2>&1 || { echo "T-PREV FAIL"; cat "$OUT/prev_token.txt"; exit 1; }
grep -qF '@@PT-ARGMAX (0 0 1 2)@@' "$OUT/prev_token.txt" || { echo "T-PREV FAIL (argmax)"; cat "$OUT/prev_token.txt"; exit 1; }
grep -qF '@@PT-ATT (65536 0 0 0 56830 8705 0 0 7684 50166 7684 0 6878 6878 44901 6878)@@' "$OUT/prev_token.txt" || { echo "T-PREV FAIL (att)"; cat "$OUT/prev_token.txt"; exit 1; }
echo "G-TF-PREV-TOKEN PASS (hand-built positional previous-token attention head; argmax 0 0 1 2)"

run tests/test_checkpoint.l > "$OUT/ckpt.txt" 2>&1 || { echo "T-CKPT FAIL"; cat "$OUT/ckpt.txt"; exit 1; }
for want in 'CP-IS-MODEL true' 'CP-LOGITS-SAME true' 'CP-SHAPE (56 56)'; do
  grep -qF "@@$want@@" "$OUT/ckpt.txt" || { echo "T-CKPT FAIL: $want"; cat "$OUT/ckpt.txt"; exit 1; }
done
echo "G-TF-CHECKPOINT PASS (save/load roundtrip, logits identical, 6,728B model file)"

run tests/test_train_det.l > "$OUT/train_det.txt" 2>&1 || { echo "T-DET FAIL"; cat "$OUT/train_det.txt"; exit 1; }
grep -qF '@@TD-SAME true@@' "$OUT/train_det.txt" || { echo "T-DET FAIL"; cat "$OUT/train_det.txt"; exit 1; }
echo "G-TF-TRAIN-DET PASS ($(grep '@@TD-LOSS20' "$OUT/train_det.txt"))"

run tests/eval_checkpoint.l > "$OUT/eval_ckpt.txt" 2>&1 || { echo "T-EVAL FAIL"; cat "$OUT/eval_ckpt.txt"; exit 1; }
for want in 'EC-COPY-EVAL (8 32 32)' 'EC-COPY-LOSS 154' 'EC-REV-EVAL (8 32 32)' 'EC-REV-LOSS 225'; do
  grep -qF "@@$want@@" "$OUT/eval_ckpt.txt" || { echo "T-EVAL FAIL: $want"; cat "$OUT/eval_ckpt.txt"; exit 1; }
done
echo "G-TF-EVAL PASS (saved Copy/Reverse checkpoints: held-out 8/8 exact, 32/32 tokens)"

run tests/test_ablations.l > "$OUT/abl.txt" 2>&1 || { echo "T-ABL FAIL"; cat "$OUT/abl.txt"; exit 1; }
for want in \
  'AB-COPY-BASE ((8 32 32) 154)' 'AB-REV-BASE ((8 32 32) 225)' \
  'AB-COPY-NOPOS ((0 4 32) 2604917)' 'AB-REV-NOPOS ((0 5 32) 813068)' \
  'AB-COPY-H0OFF ((0 13 32) 303984)' 'AB-COPY-H1OFF ((2 26 32) 130126)' \
  'AB-COPY-BOTHOFF ((0 10 32) 759091)' \
  'AB-REV-H0OFF ((2 24 32) 39561)' 'AB-REV-H1OFF ((0 8 32) 371734)' \
  'AB-REV-BOTHOFF ((0 14 32) 256236)' \
  'AB-COPY-LEN4 ((0 32 160) 2387159)' 'AB-REV-LEN4 ((0 46 160) 938887)' \
  'AB-COPY-ON-REV ((2 20 32) 316140)' 'AB-REV-ON-COPY ((2 20 32) 221564)' \
  'AB-COPY-ATT-H0 ((20 65452 20 20 20 0 0 0) (20 20 63191 36 20 2247 0 0) (20 20 20 20 20 65410 20 0) (2015 248 20 20 62787 33 390 20))' \
  'AB-REV-ATT-H1 ((20 20 20 65452 20 0 0 0) (19 19 62083 3372 19 19 0 0) (20 65410 20 20 20 20 20 0) (65389 20 20 20 20 20 20 20))'; do
  grep -qF "@@$want@@" "$OUT/abl.txt" || { echo "T-ABL FAIL: $want"; cat "$OUT/abl.txt"; exit 1; }
done
echo "G-TF-ABLATE PASS (no-position/head-knockout/OOD-length/cross-task/attention-pattern ablations)"

python3 tools/measure_cpu.py > "$OUT/cpu.txt" 2>&1 || { echo "G-TF-CPU FAIL"; cat "$OUT/cpu.txt"; exit 1; }
grep -q '^CPU-BENCH ' "$OUT/cpu.txt" || { echo "G-TF-CPU FAIL (no line)"; cat "$OUT/cpu.txt"; exit 1; }
echo "G-TF-CPU PASS ($(cat "$OUT/cpu.txt"))"
run tests/test_v3_data.l > "$OUT/v3data.txt" 2>&1 || { echo "T-V3DATA FAIL"; cat "$OUT/v3data.txt"; exit 1; }
for want in 'V3-DK-DATA (40 40 5 5 true)' 'V3-AR-DATA true' 'V3-DKL-DATA (40 35 5 true)'; do
  grep -qF "@@$want@@" "$OUT/v3data.txt" || { echo "T-V3DATA FAIL: $want"; cat "$OUT/v3data.txt"; exit 1; }
done
echo "G-TF-V3-DATA PASS (Dyck-2 L6 + LM split 35/5, arithmetic 10..17 sums verified)"

run tests/eval_v3.l > "$OUT/v3eval.txt" 2>&1 || { echo "T-V3EVAL FAIL"; cat "$OUT/v3eval.txt"; exit 1; }
for want in 'EV3-DK-EVAL (5 10 0 5 5 5)' 'EV3-DK-LOSS 45491' 'EV3-DKLM-EVAL (0 5 23 35)' 'EV3-DKLM-LOSS 38054' 'EV3-AR-EVAL (5 8 21 24)' 'EV3-AR-LOSS 42044'; do
  grep -qF "@@$want@@" "$OUT/v3eval.txt" || { echo "T-V3EVAL FAIL: $want"; cat "$OUT/v3eval.txt"; exit 1; }
done
echo "G-TF-V3-EVAL PASS (legacy Dyck classification negative; Dyck-2 LM token 23/35 loss38054; arithmetic exact5/8 token21/24 loss42044)"

python3 tools/measure_train_time.py > "$OUT/train_time.txt" 2>&1 || { echo "G-TF-TRAIN-TIMING FAIL"; cat "$OUT/train_time.txt"; exit 1; }
grep -q '^TRAIN-BENCH ' "$OUT/train_time.txt" || { echo "G-TF-TRAIN-TIMING FAIL (no line)"; cat "$OUT/train_time.txt"; exit 1; }
echo "G-TF-TRAIN-TIMING PASS ($(cat "$OUT/train_time.txt"))"
python3 tools/measure_seq_scale.py > "$OUT/seq_scale.txt" 2>&1 || { echo "G-TF-SEQ-SCALE FAIL"; cat "$OUT/seq_scale.txt"; exit 1; }
grep -q '^SEQ-SCALE ' "$OUT/seq_scale.txt" || { echo "G-TF-SEQ-SCALE FAIL (no line)"; cat "$OUT/seq_scale.txt"; exit 1; }
echo "G-TF-SEQ-SCALE PASS ($(cat "$OUT/seq_scale.txt"))"
# G-LAT-TRAIL: packed 16x4 candidate grid threshold elimination + trail rollback/commit
run tests/test_lattice_trail.l > "$OUT/lat_trail.txt" 2>&1 || { echo "G-LAT-TRAIL FAIL (run)"; cat "$OUT/lat_trail.txt"; exit 1; }
for want in 'LAT-INIT (64 4)' 'LAT-ELIM (2 2 62 2)' 'LAT-BRANCH (1 1 0 61)' 'LAT-ROLLBACK (0 4 1 1 64)' 'LAT-BRANCH2 (1 1)' 'LAT-COMMIT (0 1 1)'; do
  grep -qF "@@$want@@" "$OUT/lat_trail.txt" || { echo "G-LAT-TRAIL FAIL: $want"; cat "$OUT/lat_trail.txt"; exit 1; }
done
echo "G-LAT-TRAIL PASS (packed 16x4 candidate grid, threshold eliminate, branch/rollback delta=0, commit)"
# G-LAT-GRAD: Q16 finite-difference check for looped bidirectional lattice model
# (loop body + outer loop LayerNorm + per-loop BCE/CE/conflict heads + Win).
run tests/test_lat_grad.l > "$OUT/lat_grad.txt" 2>&1 || { echo "G-LAT-GRAD FAIL (run)"; cat "$OUT/lat_grad.txt"; exit 1; }
grep -qF '@@LAT-FD-OK true@@' "$OUT/lat_grad.txt" || { echo "G-LAT-GRAD FAIL (fd mismatch)"; cat "$OUT/lat_grad.txt"; exit 1; }
echo "G-LAT-GRAD PASS ($(grep -o '@@LAT-FD-MAX [0-9-]*@@' "$OUT/lat_grad.txt" | head -1) finite-diff matches analytic for Win/layer/loop-LN/heads)"
# G-LAT-MULTI-GRAD: H=2 multi-head + loop-averaged loss finite-difference gate
run tests/test_lat_grad_multi.l > "$OUT/lat_grad_multi.txt" 2>&1 || { echo "G-LAT-MULTI-GRAD FAIL (run)"; cat "$OUT/lat_grad_multi.txt"; exit 1; }
grep -qF '@@LAT-FD-MAX 943@@' "$OUT/lat_grad_multi.txt" || { echo "G-LAT-MULTI-GRAD FAIL (max)"; cat "$OUT/lat_grad_multi.txt"; exit 1; }
grep -qF '@@LAT-FD-OK true@@' "$OUT/lat_grad_multi.txt" || { echo "G-LAT-MULTI-GRAD FAIL (ok)"; cat "$OUT/lat_grad_multi.txt"; exit 1; }
echo "G-LAT-MULTI-GRAD PASS (H=2 + loop-avg loss FD max 943 Q16)"
# G-SUDOKU-BASE: fixed dataset, encoding, symbolic baseline, untrained forward
run tests/test_sudoku_base.l > "$OUT/sudoku_base.txt" 2>&1 || { echo "G-SUDOKU-BASE FAIL (run)"; cat "$OUT/sudoku_base.txt"; exit 1; }
for want in 'SD-DATA (96 96 40)' 'SD-SYM-HELD (32 32 32 8 8 0 40)' 'SD-SYM-TRAIN (80 80 80 16 16 0 96)' 'SD-VALID0 true' 'SD-ENC (64 64 16)' 'SD-PRED-LEN (16 1)'; do
  grep -qF "@@$want@@" "$OUT/sudoku_base.txt" || { echo "G-SUDOKU-BASE FAIL: $want"; cat "$OUT/sudoku_base.txt"; exit 1; }
done
echo "G-SUDOKU-BASE PASS (96/96/40 records, symbolic 32/32 valid + 8/8 unsat, encoding + forward smoke)"

echo "NS0007-TRANSFORMER-ALL-PASS"
