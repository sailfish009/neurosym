#!/usr/bin/env bash
# Verify recorded LDT-state experiments (v2/v3/v4) without rerunning training.
set -euo pipefail
cd "$(dirname "$0")"
python3 - <<'PY'
import hashlib, json, sys
from pathlib import Path
checks = [
 ('docs/prereg-0006-ldt-states.md','out/prereg-0006-ldt-states.sha256','out/ldt_results.json'),
 ('docs/prereg-0006-ldt-v3.md','out/prereg-0006-ldt-v3.sha256','out/ldt_v3_results.json'),
 ('docs/prereg-0006-ldt-v4.md','out/prereg-0006-ldt-v4.sha256','out/ldt_v4_results.json'),
 ('docs/prereg-0006-ldt-v5.md','out/prereg-0006-ldt-v5.sha256','out/ldt_v5_results.json'),
 ('docs/prereg-0006-ldt-v6.md','out/prereg-0006-ldt-v6.sha256','out/ldt_v6_results.json'),
 ('docs/prereg-0007-ldt-v7.md','out/prereg-0007-ldt-v7.sha256','out/ldt_v7_results.json'),
]
for pr, hf, rf in checks:
    h = hashlib.sha256(Path(pr).read_bytes()).hexdigest()
    rec = Path(hf).read_text().split()[0]
    if h != rec:
        print('G-LDT-SWEEP FAIL hash', pr); sys.exit(1)
    r = json.loads(Path(rf).read_text())
    if not r['verdicts']['H4_symbolic']['pass']:
        print('G-LDT-SWEEP FAIL H4', rf); sys.exit(1)
    for name, arm in r['arms'].items():
        if arm['rc'] != 0 or arm['done'] != arm['arm_id']:
            print('G-LDT-SWEEP FAIL arm', rf, name); sys.exit(1)
print('G-LDT-SWEEP PASS (recorded v2-v7; H4 PASS all; artifacts consistent)')
PY
