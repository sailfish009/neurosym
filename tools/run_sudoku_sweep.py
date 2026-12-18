#!/usr/bin/env python3
"""Run the pre-registered 4-arm 4x4 Sudoku sweep (neurosym_v0.0007).

Writes config files, runs Maru arms in parallel (16-core host), parses emitted
records, writes out/sudoku_results.json, prints table + H1-H4 verdicts.
"""
import json, os, re, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'out'
OUT.mkdir(exist_ok=True)

ARMS = [
    ('A_T1', 1, 1, 'SD-TRAIN'),
    ('A_T2', 2, 2, 'SD-TRAIN'),
    ('A_T4', 3, 4, 'SD-TRAIN'),
    ('A_T8', 4, 8, 'SD-TRAIN'),
    ('D2_shuf_T8', 5, 8, 'SD-TRAIN-SHUFFLED'),
]
STEPS = 600
LR0 = 655
TIMEOUT = 2400

def cfg_text(arm_id, t, data):
    return (f'(define SD-ARM-ID {arm_id})\n'
            f'(define SD-T {t})\n'
            f'(define SD-STEPS {STEPS})\n'
            f'(define SD-LR0 {LR0})\n'
            f'(define SD-DATA {data})\n')

def run_arm(name, arm_id, t, data):
    cfg = OUT / f'cfg_{name}.l'
    cfg.write_text(cfg_text(arm_id, t, data))
    outpath = OUT / f'sudoku_arm_{name}.txt'
    cmd = (f'source {ROOT}/tools/maru_env.sh && '
           f'timeout {TIMEOUT} "$MARU" $FILES tests/support.l {cfg} tests/run_sudoku_arm.l')
    t0 = time.time()
    with open(outpath, 'w') as fh:
        p = subprocess.run(['bash', '-lc', cmd], cwd=ROOT, stdout=fh,
                           stderr=subprocess.STDOUT)
    wall = time.time() - t0
    return p.returncode, wall, outpath

def parse_line(txt, tag):
    m = re.search(r'@@' + re.escape(tag) + r' (.*?)@@', txt)
    if not m:
        return None
    return m.group(1).strip()

def parse_ints(s):
    return [int(x) for x in re.findall(r'-?\d+', s)]

def main():
    # symbolic baseline + dataset smoke first
    base_cmd = (f'source {ROOT}/tools/maru_env.sh && '
                f'"$MARU" $FILES tests/support.l tests/test_sudoku_base.l')
    base = subprocess.run(['bash', '-lc', base_cmd], cwd=ROOT,
                          capture_output=True, text=True)
    (OUT / 'sudoku_base.txt').write_text(base.stdout + base.stderr)
    if base.returncode != 0 or '@@SD-SYM-HELD (32 32 32 8 8 0 40)@@' not in base.stdout:
        print('baseline/gate failed', base.returncode)
        print(base.stdout, base.stderr)
        sys.exit(1)
    base_txt = base.stdout
    sym = parse_ints(parse_line(base_txt, 'SD-SYM-HELD'))

    procs = []
    for name, arm_id, t, data in ARMS:
        cfg = OUT / f'cfg_{name}.l'
        cfg.write_text(cfg_text(arm_id, t, data))
        outpath = OUT / f'sudoku_arm_{name}.txt'
        cmd = (f'source {ROOT}/tools/maru_env.sh && '
               f'timeout {TIMEOUT} "$MARU" $FILES tests/support.l {cfg} tests/run_sudoku_arm.l')
        t0 = time.time()
        fh = open(outpath, 'w')
        p = subprocess.Popen(['bash', '-lc', cmd], cwd=ROOT, stdout=fh,
                             stderr=subprocess.STDOUT)
        procs.append((name, arm_id, t, data, p, fh, outpath, t0))
    results = {}
    for name, arm_id, t, data, p, fh, outpath, t0 in procs:
        rc = p.wait()
        fh.close()
        wall = time.time() - t0
        txt = outpath.read_text()
        train = parse_line(txt, 'ARM-TRAIN')
        ev = parse_line(txt, 'ARM-EVAL')
        ass = parse_line(txt, 'ARM-ASSUR')
        done = parse_line(txt, 'ARM-DONE')
        results[name] = {
            'arm_id': arm_id, 'T': t, 'data': data, 'steps': STEPS, 'lr0': LR0,
            'wall_s': round(wall, 2), 'rc': rc,
            'train': parse_ints(train) if train else None,
            'eval': parse_ints(ev)[1:] if ev else None,
            'assurance': parse_ints(ass)[1:] if ass else None,
            'done': parse_ints(done)[0] if done else None,
        }
        print(f'{name}: rc={rc} wall={wall:.1f}s train={results[name]["train"]} '
              f'eval={results[name]["eval"]} assur={results[name]["assurance"]}')

    sym_flat = sym  # vn solved exact in_n in_unsat bt nodes
    h4 = (sym_flat[0] == 32 and sym_flat[1] == 32 and sym_flat[2] == 32
          and sym_flat[3] == 8 and sym_flat[4] == 8)
    def ex(name):
        e = results.get(name, {}).get('eval')
        return e[1] if e else None
    t1, t2, t4, t8 = ex('A_T1'), ex('A_T2'), ex('A_T4'), ex('A_T8')
    shuf = ex('D2_shuf_T8')
    h1 = (None not in (t1, t2, t4, t8) and t8 >= t1 + 4
          and t2 >= t1 and t4 >= t2 and t8 >= t4)
    h2_details = {}
    h2 = True
    for name, *_ in ARMS:
        a = results.get(name, {}).get('assurance')
        if not a:
            h2 = False; continue
        # (vn acc rej accex accwrong fbsol unsound in_n ctp kins)
        ok = (a[6] == 0 and a[3] == a[1] and a[5] == a[2])
        h2_details[name] = {'ok': ok, 'acc': a[1], 'rej': a[2], 'accex': a[3],
                            'accwrong': a[4], 'fbsol': a[5], 'unsound': a[6]}
        if not ok: h2 = False
    h3 = (shuf is not None and t8 is not None and shuf < 4 and shuf < t8
          and t1 is not None and t1 < t8)
    out = {
        'prereg': 'docs/prereg-0006-sudoku.md',
        'symbolic_heldout': {'valid_n': sym[0], 'solved': sym[1], 'exact': sym[2],
                             'invalid_n': sym[3], 'invalid_unsat': sym[4],
                             'backtracks': sym[5], 'nodes': sym[6]},
        'arms': results,
        'verdicts': {
            'H1_loop_scaling': {'pass': bool(h1), 'exact_T1': t1, 'exact_T2': t2,
                                'exact_T4': t4, 'exact_T8': t8},
            'H2_assurance': {'pass': bool(h2), 'details': h2_details},
            'H3_controls': {'pass': bool(h3), 'D1_T1_exact': t1,
                            'D2_shuffled_T8_exact': shuf, 'T8_exact': t8},
            'H4_symbolic': {'pass': bool(h4), 'heldout': sym_flat},
        },
    }
    (OUT / 'sudoku_results.json').write_text(json.dumps(out, indent=2))
    print('\nSYMBOLIC', out['symbolic_heldout'])
    print('VERDICTS', json.dumps(out['verdicts'], indent=2))
    ok = all(v['pass'] for v in out['verdicts'].values()) and all(
        r['rc'] == 0 and r['done'] == r['arm_id'] for r in results.values())
    print('SUDOKU-SWEEP-COMPLETE' if ok else 'SUDOKU-SWEEP-COMPLETE-WITH-FAILED-VERDICTS')
if __name__ == '__main__':
    main()
