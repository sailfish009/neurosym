#!/usr/bin/env python3
"""Run pre-registered LDT v6 (inference-loop sweep + low-lr T2)."""
import json, re, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'out'; OUT.mkdir(exist_ok=True)
ARMS = [
    ('T1_lr655', 1, 1, 655, 'SD-TRAIN'),
    ('T2_lr328', 2, 2, 328, 'SD-TRAIN'),
    ('D2_shuf_T1', 3, 1, 655, 'SD-TRAIN-SHUFFLED'),
]
STEPS, SUBSET, TIMEOUT = 3000, 16, 3600
LOOPS = [1, 2, 4, 8, 16]

def cfg_text(arm_id, t, lr0, data):
    return (f'(define LDT-ARM-ID {arm_id})\n(define LDT-T {t})\n'
            f'(define LDT-STEPS {STEPS})\n(define LDT-LR0 {lr0})\n'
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
    for name, arm_id, t, lr0, data in ARMS:
        cfg = OUT / f'cfg_ldt6_{name}.l'; cfg.write_text(cfg_text(arm_id, t, lr0, data))
        outpath = OUT / f'ldt6_arm_{name}.txt'
        cmd = (f'source {ROOT}/tools/maru_env.sh && timeout {TIMEOUT} '
               f'"$MARU" $FILES tests/support.l {cfg} tests/run_ldt_arm_v6.l')
        t0 = time.time(); fh = open(outpath, 'w')
        p = subprocess.Popen(['bash', '-lc', cmd], cwd=ROOT, stdout=fh,
                             stderr=subprocess.STDOUT)
        procs.append((name, arm_id, t, lr0, data, p, fh, outpath, t0))
    results = {}
    for name, arm_id, t, lr0, data, p, fh, outpath, t0 in procs:
        rc = p.wait(); fh.close(); wall = time.time() - t0
        txt = outpath.read_text()
        train = parse_line(txt, 'LDT6-TRAIN')
        loops = {L: parse_ints(parse_line(txt, f'LDT6-L{L}')) for L in LOOPS}
        done = parse_line(txt, 'LDT6-DONE')
        results[name] = {
            'arm_id': arm_id, 'T_train': t, 'lr0': lr0, 'data': data,
            'subset': SUBSET, 'steps': STEPS, 'wall_s': round(wall, 2), 'rc': rc,
            'train': parse_ints(train),
            'eval_by_loop': {str(L): (v[1:] if v else None) for L, v in loops.items()},
            'done': parse_ints(done)[0] if done else None,
        }
        print(f'{name}: rc={rc} wall={wall:.1f}s train={results[name]["train"]} '
              f'L1={results[name]["eval_by_loop"]["1"]} L2={results[name]["eval_by_loop"]["2"]} '
              f'L4={results[name]["eval_by_loop"]["4"]} L8={results[name]["eval_by_loop"]["8"]} '
              f'L16={results[name]["eval_by_loop"]["16"]}')
    def der(name, L):
        e = results[name]['eval_by_loop'][str(L)]
        if not e: return None
        ded, uns = e[1], e[2]
        return {'wrong_elim': (ded - uns)/768.0, 'sol_keep': (256-uns)/256.0,
                'unsound_rate': (uns/ded) if ded else 0.0,
                'blank_exact': e[5], 'solved': e[4], 'deduced': ded, 'unsound': uns}
    d = {(n, L): der(n, L) for n in results for L in LOOPS}
    base1 = d[('T1_lr655', 1)]
    h1 = False
    if base1:
        for L in (2,4,8,16):
            x = d[('T1_lr655', L)]
            if x and x['wrong_elim'] >= base1['wrong_elim']+0.15 \
               and x['sol_keep'] >= base1['sol_keep']+0.15 \
               and x['unsound_rate'] <= 0.10:
                h1 = True
    t2 = d[('T2_lr328', 2)]
    h2 = bool(t2 and t2['unsound_rate'] <= 0.10 and t2['wrong_elim'] >= 0.25
              and t2['sol_keep'] >= 0.50)
    # best loop for each T1 contrast by blank_exact
    best_t1 = max((d[('T1_lr655', L)] for L in LOOPS if d[('T1_lr655', L)]),
                  key=lambda x: x['blank_exact']) if base1 else None
    best_d2 = max((d[('D2_shuf_T1', L)] for L in LOOPS if d[('D2_shuf_T1', L)]),
                  key=lambda x: x['blank_exact']) if d[('D2_shuf_T1', 1)] else None
    h3 = bool(best_t1 and best_d2 and
              best_d2['sol_keep'] <= best_t1['sol_keep']-0.15 and
              best_d2['blank_exact'] <= best_t1['blank_exact']-16)
    h4 = sym[0]==32 and sym[1]==32 and sym[2]==32 and sym[3]==8 and sym[4]==8
    out = {
        'prereg': 'docs/prereg-0006-ldt-v6.md',
        'symbolic_heldout': sym,
        'arms': results,
        'derived': {n: {str(L): d[(n,L)] for L in LOOPS} for n in results},
        'verdicts': {
            'H1_inference_loop_scaling': {'pass': bool(h1), 'T1_lr655': {str(L): d[('T1_lr655',L)] for L in LOOPS}},
            'H2_low_lr_T2': {'pass': bool(h2), 'T2_lr328_T2': t2},
            'H3_control': {'pass': bool(h3), 'D2_best': best_d2, 'T1_best': best_t1},
            'H4_symbolic': {'pass': bool(h4), 'heldout': sym},
        },
    }
    (OUT / 'ldt_v6_results.json').write_text(json.dumps(out, indent=2))
    print('\nVERDICTS', json.dumps({k:v['pass'] for k,v in out['verdicts'].items()}))
    print(json.dumps(out['verdicts'], indent=2)[:4000])
    ok = all(v['pass'] for v in out['verdicts'].values()) and all(
        r['rc']==0 and r['done']==r['arm_id'] for r in results.values())
    print('LDT6-SWEEP-COMPLETE' if ok else 'LDT6-SWEEP-COMPLETE-WITH-FAILED-VERDICTS')
if __name__ == '__main__':
    main()
