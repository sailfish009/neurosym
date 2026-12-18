#!/usr/bin/env python3
"""Run pre-registered LDT-state-conditioned sweep (neurosym_v0.0007)."""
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
STEPS, LR0, TIMEOUT = 600, 655, 2400

def cfg_text(arm_id, t, data):
    return (f'(define LDT-ARM-ID {arm_id})\n(define LDT-T {t})\n'
            f'(define LDT-STEPS {STEPS})\n(define LDT-LR0 {LR0})\n'
            f'(define LDT-DATA {data})\n(emit "CFG" LDT-ARM-ID)\n')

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
    (OUT / 'sudoku_base.txt').write_text(base.stdout + base.stderr)
    if base.returncode != 0 or '@@SD-SYM-HELD (32 32 32 8 8 0 40)@@' not in base.stdout:
        print('baseline failed', base.stdout, base.stderr); sys.exit(1)
    sym = parse_ints(parse_line(base.stdout, 'SD-SYM-HELD'))
    procs = []
    for name, arm_id, t, data in ARMS:
        cfg = OUT / f'cfg_ldt_{name}.l'; cfg.write_text(cfg_text(arm_id, t, data))
        outpath = OUT / f'ldt_arm_{name}.txt'
        cmd = (f'source {ROOT}/tools/maru_env.sh && timeout {TIMEOUT} '
               f'"$MARU" $FILES tests/support.l {cfg} tests/run_ldt_arm.l')
        t0 = time.time(); fh = open(outpath, 'w')
        p = subprocess.Popen(['bash', '-lc', cmd], cwd=ROOT, stdout=fh,
                             stderr=subprocess.STDOUT)
        procs.append((name, arm_id, t, data, p, fh, outpath, t0))
    results = {}
    for name, arm_id, t, data, p, fh, outpath, t0 in procs:
        rc = p.wait(); fh.close(); wall = time.time() - t0
        txt = outpath.read_text()
        train = parse_line(txt, 'LDT-ARM-TRAIN')
        ev = parse_line(txt, 'LDT-ARM-EVAL')
        done = parse_line(txt, 'LDT-ARM-DONE')
        results[name] = {
            'arm_id': arm_id, 'T': t, 'data': data, 'steps': STEPS,
            'lr0': LR0, 'wall_s': round(wall, 2), 'rc': rc,
            'train': parse_ints(train), 'eval': parse_ints(ev)[1:] if ev else None,
            'done': parse_ints(done)[0] if done else None,
        }
        print(f'{name}: rc={rc} wall={wall:.1f}s train={results[name]["train"]} '
              f'eval={results[name]["eval"]}')
    def e(name, idx):
        x = results.get(name, {}).get('eval')
        return x[idx] if x else None
    # eval tuple: vn ded uns pu solved cellex ctp cfn
    def sound(name):
        d, u = e(name, 1), e(name, 2)
        return None if d is None else d - u
    def rate(name):
        d, u = e(name, 1), e(name, 2)
        return None if not d else u / d
    t1s, t2s, t4s, t8s = sound('A_T1'), sound('A_T2'), sound('A_T4'), sound('A_T8')
    t1c, t8c = e('A_T1', 5), e('A_T8', 5)
    t8r = rate('A_T8')
    h1 = (None not in (t1s, t2s, t4s, t8s, t1c, t8c, t8r)
          and t1s > 0 and t8s >= 1.25 * t1s and t8c >= t1c + 32
          and t8r <= 0.10 and t2s >= t1s and t4s >= t2s and t8s >= t4s)
    h2 = any(rate(n) is not None and rate(n) <= 0.10 and sound(n) >= 100
             for n in ('A_T2', 'A_T4', 'A_T8'))
    d2s, d2c = sound('D2_shuf_T8'), e('D2_shuf_T8', 5)
    h3 = (None not in (d2s, d2c, t8s, t8c)
          and d2c <= t8c - 32 and d2s < t8s)
    h4 = (sym[0] == 32 and sym[1] == 32 and sym[2] == 32
          and sym[3] == 8 and sym[4] == 8)
    out = {
        'prereg': 'docs/prereg-0006-ldt-states.md',
        'symbolic_heldout': sym,
        'arms': results,
        'derived': {n: {'sound': sound(n), 'unsound_rate': rate(n)}
                    for n in results},
        'verdicts': {
            'H1_loop_scaling': {'pass': bool(h1), 'sound': [t1s, t2s, t4s, t8s],
                                'blank_cell_exact': [t1c, e('A_T2', 5),
                                                     e('A_T4', 5), t8c],
                                'unsound_rate_T8': t8r},
            'H2_soundness': {'pass': bool(h2),
                             'per_arm': {n: {'sound': sound(n), 'unsound_rate': rate(n)}
                                         for n in ('A_T2', 'A_T4', 'A_T8')}},
            'H3_controls': {'pass': bool(h3), 'D2_sound': d2s,
                            'T8_sound': t8s, 'D2_blank_cell_exact': d2c,
                            'T8_blank_cell_exact': t8c},
            'H4_symbolic': {'pass': bool(h4), 'heldout': sym},
        },
    }
    (OUT / 'ldt_results.json').write_text(json.dumps(out, indent=2))
    print('\nSYMBOLIC', sym)
    print('VERDICTS', json.dumps(out['verdicts'], indent=2))
    ok = all(v['pass'] for v in out['verdicts'].values()) and all(
        r['rc'] == 0 and r['done'] == r['arm_id'] for r in results.values())
    print('LDT-SWEEP-COMPLETE' if ok else 'LDT-SWEEP-COMPLETE-WITH-FAILED-VERDICTS')
if __name__ == '__main__':
    main()
