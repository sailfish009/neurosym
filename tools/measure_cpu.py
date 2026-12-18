#!/usr/bin/env python3
"""CPU timing for Maru-native transformer forward pass (Python only times subprocesses)."""
import os, subprocess, sys, tempfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
MARU_ROOT = Path(os.environ.get("MARU_ROOT", "/research/maru_v0.0005")).resolve()
BIN = os.environ.get("MARU_RUNTIME", str(MARU_ROOT / "runtime/maru-socket"))
CH = [str(MARU_ROOT / p.strip()) for p in (MARU_ROOT / "channel.lst").read_text().splitlines() if p.strip()]
CH += [str(ROOT / p.strip()) for p in (ROOT / "channel.lst").read_text().splitlines() if p.strip()]
CH += [str(ROOT / "tests/support.l")]

def run(script, reps=3):
    best = None
    for _ in range(reps):
        t0 = time.perf_counter()
        p = subprocess.run([BIN] + CH + [str(script)], cwd=ROOT, capture_output=True, text=True, timeout=300)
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

t_small = run(ROOT / "tests/bench_small.l")
t_med = run(ROOT / "tests/bench_medium.l")
small_ms = max(0.0, t_small - base) * 1000.0 / 200.0
med_ms = max(0.0, t_med - base) * 1000.0 / 20.0
print("CPU-BENCH base_ms=%.1f small_ms_per_fwd=%.3f medium_ms_per_fwd=%.2f"
      % (base * 1000.0, small_ms, med_ms))
