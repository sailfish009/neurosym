#!/usr/bin/env bash
# Verify recorded 4x4 Sudoku sweep artifacts (does not rerun 600-step arms).
set -euo pipefail
cd "$(dirname "$0")"
python3 - <<'PY'
import hashlib, json, sys
from pathlib import Path
pr = Path('docs/prereg-0006-sudoku.md')
h = hashlib.sha256(pr.read_bytes()).hexdigest()
rec = Path('out/prereg-0006-sudoku.sha256').read_text().split()[0]
if h != rec:
    print('G-SUDOKU-SWEEP FAIL: prereg hash mismatch'); sys.exit(1)
r = json.loads(Path('out/sudoku_results.json').read_text())
if not r['verdicts']['H4_symbolic']['pass']:
    print('G-SUDOKU-SWEEP FAIL: symbolic baseline'); sys.exit(1)
for name, arm in r['arms'].items():
    if arm['rc'] != 0 or arm['done'] != arm['arm_id']:
        print('G-SUDOKU-SWEEP FAIL: arm', name); sys.exit(1)
    a = arm['assurance']
    if a[6] != 0 or a[5] != a[2]:
        print('G-SUDOKU-SWEEP FAIL: assurance invariant', name); sys.exit(1)
v = r['verdicts']
print('G-SUDOKU-SWEEP PASS (recorded; H1=%s H2=%s H3=%s H4=%s)' % (
    v['H1_loop_scaling']['pass'], v['H2_assurance']['pass'],
    v['H3_controls']['pass'], v['H4_symbolic']['pass']))
PY
