#!/usr/bin/env python3
"""CPU timing for Maru-native Q16 training step (subprocess wall time, baseline subtracted)."""
import os, subprocess, tempfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
MARU_ROOT = Path(os.environ.get("MARU_ROOT", "/research/maru_v0.0005")).resolve()
BIN = os.environ.get("MARU_RUNTIME", str(MARU_ROOT / "runtime/maru-socket"))
CH = [str(MARU_ROOT / p.strip()) for p in (MARU_ROOT / "channel.lst").read_text().splitlines() if p.strip()]
CH += [str(ROOT / p.strip()) for p in (ROOT / "channel.lst").read_text().splitlines() if p.strip()]
CH += [str(ROOT / "tests/support.l")]

def run(script, reps=2):
    best = None
    for _ in range(reps):
        t0 = time.perf_counter()
        p = subprocess.run([BIN] + CH + [str(script)], cwd=ROOT, capture_output=True, text=True, timeout=180)
        dt = time.perf_counter() - t0
        if p.returncode != 0:
            raise SystemExit(f"bench failed: {script}\n{p.stdout}\n{p.stderr}")
        if best is None or dt < best:
            best = dt
    return best

with tempfile.NamedTemporaryFile("w", suffix=".l", delete=False) as f:
    f.write('(emit "BASE" 1)\n')
    base_script = f.name
try:
    base = run(base_script)
finally:
    os.unlink(base_script)
t = run(ROOT / "tests/bench_train_step.l")
ms = max(0.0, t - base) * 1000.0 / 30.0
print("TRAIN-BENCH base_ms=%.1f step_ms=%.2f config=D8_H2_DH4_FF16_L1_maxseq16_seq8_adam"
      % (base * 1000.0, ms))
