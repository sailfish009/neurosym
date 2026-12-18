#!/usr/bin/env python3
"""Run pre-registered LDT-state v3 sweep (16 train subset, 1000 steps)."""
import json, re, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'out'; OUT.mkdir(exist_ok=True)
ARMS = [
    ('A_T1', 1, 1, 'SD-TRAIN'),
    ('A_T2', 2, 2, 'SD-TRAIN'),
    ('A_T4', 3, 4, 'SD-TRAIN'),
    ('A_T8', 4, 8, 'SD-TRAIN'),
    ('D2_shuf_T8', 5, 8, 'SD-TRAIN-SHUFFLED'),
]
STEPS, LR0, SUBSET, TIMEOUT = 1000, 655, 16, 3600

def cfg_text(arm_id, t, data):
    return (f'(define LDT-ARM-ID {arm_id})\n(define LDT-T {t})\n'
            f'(define LDT-STEPS {STEPS})\n(define LDT-LR0 {LR0})\n'
            f'(define LDT-DATA {data})\n(define LDT-SUBSET {SUBSET})\n'
            f'(emit "CFG" LDT-ARM-ID)\n')

def parse_line(txt, tag):
    m = re.search(r'@@' + re.escape(tag) + r' (.*?)@@', txt)
    return m.group(1).strip() if m else None

def parse_ints(s):
    return [int(x) for x in re.findall(r'-?\d+', s)] if s else None

def main():
    base_cmd = (f'source {ROOT}/tools/maru_env.sh && '
                f'"$MARU" $FILES tests/support.l tests/test_sudoku_base.l')
    base = subprocess.run(['bash', '-lc', base_cmd], cwd=ROOT,
                          capture_output=True, text=True)
    if base.returncode != 0 or '@@SD-SYM-HELD (32 32 32 8 8 0 40)@@' not in base.stdout:
        print('baseline failed', base.stdout, base.stderr); sys.exit(1)
    sym = parse_ints(parse_line(base.stdout, 'SD-SYM-HELD'))
    procs = []
    for name, arm_id, t, data in ARMS:
        cfg = OUT / f'cfg_ldt3_{name}.l'; cfg.write_text(cfg_text(arm_id, t, data))
        outpath = OUT / f'ldt3_arm_{name}.txt'
        cmd = (f'source {ROOT}/tools/maru_env.sh && timeout {TIMEOUT} '
               f'"$MARU" $FILES tests/support.l {cfg} tests/run_ldt_arm_v3.l')
        t0 = time.time(); fh = open(outpath, 'w')
        p = subprocess.Popen(['bash', '-lc', cmd], cwd=ROOT, stdout=fh,
                             stderr=subprocess.STDOUT)
        procs.append((name, arm_id, t, data, p, fh, outpath, t0))
    results = {}
    for name, arm_id, t, data, p, fh, outpath, t0 in procs:
        rc = p.wait(); fh.close(); wall = time.time() - t0
        txt = outpath.read_text()
        train = parse_line(txt, 'LDT3-TRAIN')
        evt = parse_line(txt, 'LDT3-EVALT')
        ev16 = parse_line(txt, 'LDT3-EVAL16')
        done = parse_line(txt, 'LDT3-DONE')
        results[name] = {
            'arm_id': arm_id, 'T': t, 'data': data, 'subset': SUBSET,
            'steps': STEPS, 'lr0': LR0, 'wall_s': round(wall, 2), 'rc': rc,
            'train': parse_ints(train),
            'eval_t': parse_ints(evt)[1:] if evt else None,
            'eval_16': parse_ints(ev16)[1:] if ev16 else None,
            'done': parse_ints(done)[0] if done else None,
        }
        print(f'{name}: rc={rc} wall={wall:.1f}s train={results[name]["train"]} '
              f'evalT={results[name]["eval_t"]} eval16={results[name]["eval_16"]}')
    def e(name, idx):
        x = results.get(name, {}).get('eval_t'); return x[idx] if x else None
    def sound(name):
        d, u = e(name, 1), e(name, 2); return None if d is None else d - u
    def rate(name):
        d, u = e(name, 1), e(name, 2); return None if not d else u / d
    s1, s2, s4, s8 = sound('A_T1'), sound('A_T2'), sound('A_T4'), sound('A_T8')
    c1, c8 = e('A_T1', 5), e('A_T8', 5)
    r8 = rate('A_T8')
    h1 = (None not in (s1, s2, s4, s8, c1, c8, r8)
          and s1 > 0 and s8 >= 1.25 * s1 and c8 >= c1 + 32
          and r8 <= 0.10 and s2 >= s1 and s4 >= s2 and s8 >= s4)
    h2 = any(rate(n) is not None and rate(n) <= 0.10 and sound(n) >= 100
             for n in ('A_T2', 'A_T4', 'A_T8'))
    d2s, d2c = sound('D2_shuf_T8'), e('D2_shuf_T8', 5)
    h3 = (None not in (d2s, d2c, s8, c8)
          and d2c <= c8 - 32 and d2s < s8)
    h4 = sym[0] == 32 and sym[1] == 32 and sym[2] == 32 and sym[3] == 8 and sym[4] == 8
    out = {
        'prereg': 'docs/prereg-0006-ldt-v3.md',
        'symbolic_heldout': sym,
        'arms': results,
        'derived': {n: {'sound': sound(n), 'unsound_rate': rate(n)}
                    for n in results},
        'verdicts': {
            'H1_loop_scaling': {'pass': bool(h1), 'sound': [s1, s2, s4, s8],
                                'blank_cell_exact': [c1, e('A_T2', 5),
                                                     e('A_T4', 5), c8],
                                'unsound_rate_T8': r8},
            'H2_soundness': {'pass': bool(h2),
                             'per_arm': {n: {'sound': sound(n), 'unsound_rate': rate(n)}
                                         for n in ('A_T2', 'A_T4', 'A_T8')}},
            'H3_controls': {'pass': bool(h3), 'D2_sound': d2s,
                            'T8_sound': s8, 'D2_blank_cell_exact': d2c,
                            'T8_blank_cell_exact': c8},
            'H4_symbolic': {'pass': bool(h4), 'heldout': sym},
        },
    }
    (OUT / 'ldt_v3_results.json').write_text(json.dumps(out, indent=2))
    print('\nVERDICTS', json.dumps(out['verdicts'], indent=2))
    ok = all(v['pass'] for v in out['verdicts'].values()) and all(
        r['rc'] == 0 and r['done'] == r['arm_id'] for r in results.values())
    print('LDT3-SWEEP-COMPLETE' if ok else 'LDT3-SWEEP-COMPLETE-WITH-FAILED-VERDICTS')
if __name__ == '__main__':
    main()
