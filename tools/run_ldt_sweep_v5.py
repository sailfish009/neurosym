#!/usr/bin/env python3
"""Run pre-registered LDT-state v5 sweep (D16 FF32 H2 loop-avg, 3000 steps)."""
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
STEPS, LR0, SUBSET, TIMEOUT = 3000, 655, 16, 3600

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
        cfg = OUT / f'cfg_ldt5_{name}.l'; cfg.write_text(cfg_text(arm_id, t, data))
        outpath = OUT / f'ldt5_arm_{name}.txt'
        cmd = (f'source {ROOT}/tools/maru_env.sh && timeout {TIMEOUT} '
               f'"$MARU" $FILES tests/support.l {cfg} tests/run_ldt_arm_v5.l')
        t0 = time.time(); fh = open(outpath, 'w')
        p = subprocess.Popen(['bash', '-lc', cmd], cwd=ROOT, stdout=fh,
                             stderr=subprocess.STDOUT)
        procs.append((name, arm_id, t, data, p, fh, outpath, t0))
    results = {}
    for name, arm_id, t, data, p, fh, outpath, t0 in procs:
        rc = p.wait(); fh.close(); wall = time.time() - t0
        txt = outpath.read_text()
        train = parse_line(txt, 'LDT5-TRAIN')
        evt = parse_line(txt, 'LDT5-EVALT')
        ev16 = parse_line(txt, 'LDT5-EVAL16')
        done = parse_line(txt, 'LDT5-DONE')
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
    def derived(t):
        x = results.get(t, {}).get('eval_t')
        if not x: return None
        ded, uns = x[1], x[2]
        return {'wrong_elim': (ded - uns) / 768.0,
                'sol_keep': (256 - uns) / 256.0,
                'unsound_rate': (uns / ded) if ded else 0.0,
                'blank_exact': x[5], 'solved': x[4],
                'deduced': ded, 'unsound': uns}
    dv = {n: derived(n) for n in results}
    h1 = False
    if all(dv[n] for n in ('A_T1','A_T2','A_T4','A_T8')):
        d1, d8 = dv['A_T1'], dv['A_T8']
        h1 = (d8['wrong_elim'] >= d1['wrong_elim'] + 0.15
              and d8['sol_keep'] >= d1['sol_keep'] + 0.15
              and d8['unsound_rate'] <= 0.10
              and dv['A_T2']['wrong_elim'] >= d1['wrong_elim']
              and dv['A_T4']['wrong_elim'] >= dv['A_T2']['wrong_elim']
              and d8['wrong_elim'] >= dv['A_T4']['wrong_elim'])
    h2 = any(dv[n] and dv[n]['unsound_rate'] <= 0.10
             and dv[n]['wrong_elim'] >= 0.25 and dv[n]['sol_keep'] >= 0.50
             for n in ('A_T2','A_T4','A_T8'))
    h3 = False
    if dv['D2_shuf_T8'] and dv['A_T8']:
        h3 = (dv['D2_shuf_T8']['sol_keep'] <= dv['A_T8']['sol_keep'] - 0.15
              and dv['D2_shuf_T8']['blank_exact'] <= dv['A_T8']['blank_exact'] - 16)
    h4 = sym[0] == 32 and sym[1] == 32 and sym[2] == 32 and sym[3] == 8 and sym[4] == 8
    out = {
        'prereg': 'docs/prereg-0006-ldt-v5.md',
        'symbolic_heldout': sym,
        'arms': results,
        'derived': dv,
        'verdicts': {
            'H1_loop_scaling': {'pass': bool(h1),
                'wrong_elim': [dv[n] and dv[n]['wrong_elim'] for n in ('A_T1','A_T2','A_T4','A_T8')],
                'sol_keep': [dv[n] and dv[n]['sol_keep'] for n in ('A_T1','A_T2','A_T4','A_T8')],
                'unsound_rate': [dv[n] and dv[n]['unsound_rate'] for n in ('A_T1','A_T2','A_T4','A_T8')]},
            'H2_soundness': {'pass': bool(h2),
                'per_arm': {n: dv[n] for n in ('A_T2','A_T4','A_T8')}},
            'H3_controls': {'pass': bool(h3), 'D2': dv['D2_shuf_T8'], 'T8': dv['A_T8']},
            'H4_symbolic': {'pass': bool(h4), 'heldout': sym},
        },
    }
    (OUT / 'ldt_v5_results.json').write_text(json.dumps(out, indent=2))
    print('\nDERIVED', json.dumps(dv, indent=2))
    print('VERDICTS', json.dumps(out['verdicts'], indent=2))
    ok = all(v['pass'] for v in out['verdicts'].values()) and all(
        r['rc'] == 0 and r['done'] == r['arm_id'] for r in results.values())
    print('LDT5-SWEEP-COMPLETE' if ok else 'LDT5-SWEEP-COMPLETE-WITH-FAILED-VERDICTS')
if __name__ == '__main__':
    main()
