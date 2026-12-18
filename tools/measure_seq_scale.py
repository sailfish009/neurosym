#!/usr/bin/env python3
"""Sequence-length scaling for Maru Q16 transformer forward/train-step (D8 L1)."""
import os, subprocess, tempfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
MARU_ROOT = Path(os.environ.get("MARU_ROOT", "/research/maru_v0.0005")).resolve()
BIN = os.environ.get("MARU_RUNTIME", str(MARU_ROOT / "runtime/maru-socket"))
CH = [str(MARU_ROOT / p.strip()) for p in (MARU_ROOT / "channel.lst").read_text().splitlines() if p.strip()]
CH += [str(ROOT / p.strip()) for p in (ROOT / "channel.lst").read_text().splitlines() if p.strip()]
CH += [str(ROOT / "tests/support.l")]

def run_script(body, reps=1):
    with tempfile.NamedTemporaryFile("w", suffix=".l", delete=False) as f:
        f.write(body)
        path = f.name
    try:
        best = None
        for _ in range(reps):
            t0 = time.perf_counter()
            p = subprocess.run([BIN] + CH + [path], cwd=ROOT, capture_output=True, text=True, timeout=300)
            dt = time.perf_counter() - t0
            if p.returncode != 0:
                raise SystemExit(f"failed:\n{p.stdout}\n{p.stderr}")
            if best is None or dt < best:
                best = dt
        return best
    finally:
        os.unlink(path)

base = run_script('(emit "BASE" 1)\n', reps=2)
res = {}
for seq in (8, 16, 32, 64):
    toks = " ".join(str((i * 7) % 16) for i in range(seq))
    tgts = " ".join(str((i * 5 + 3) % 16) for i in range(seq))
    common = f'''(define S-M (tf-random-model 16 8 2 4 16 {seq} 1 12345))
(define S-X (tf-array-of-list (list {toks})))
(define S-Y (tf-array-of-list (list {tgts})))
(define S-K (tf-new {seq}))
(tf-fill! S-K {seq} 1)
(define S-ST (tf-adam-init S-M))
'''
    fwd_body = common + f'''(define I 0)
(while (< I 3) (tf-forward-cache S-M S-X) (set I (+ I 1)))
(emit "FWD-DONE" I)
'''
    step_body = common + f'''(define I 0)
(while (< I 2)
  (let ((b (tf-backward-masked S-M S-X S-Y S-K)))
    (set S-ST (tf-adam-step! S-M b S-ST 197)))
  (set I (+ I 1)))
(emit "STEP-DONE" I)
'''
    tfwd = run_script(fwd_body, reps=2)
    tstep = run_script(step_body, reps=1)
    res[seq] = (max(0.0, tfwd - base) * 1000.0 / 3.0,
                max(0.0, tstep - base) * 1000.0 / 2.0)
print("SEQ-SCALE base_ms=%.1f " % (base * 1000.0) +
      " ".join("fwd%d=%.2f step%d=%.2f" % (s, res[s][0], s, res[s][1]) for s in (8, 16, 32, 64)))
