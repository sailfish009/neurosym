#!/usr/bin/env python3
"""G-NS-HORN-SOLVER-0098: single-runtime Maru Q16 + BFS + condition kernel."""
import hashlib, json, math, random, re, subprocess, sys, time
from collections import deque
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
MARU=Path('/research/maru_v0.0029')
sys.path.insert(0,str(ROOT/'tools'))
import run_horn_cond_bench as hc
import run_horn_cond_q16_bench as hcq
import run_lrtm_q16_bench as qb

Q=65536
def q16(v): return int(round(v*Q))
def make_lut(): return [q16(math.tanh(-4.0+i/128.0)) for i in range(1025)]
def fmt_list(xs): return '(list '+' '.join(str(x) for x in xs)+')'
def forward_q16(x,W1,b1,W2,b2,lut):
    xq=[v*Q for v in x]; raw=[]
    for i in range(len(W1)):
        s=0
        for j in range(len(xq)): s+=qb.bq_mul(W1[i][j],xq[j])
        raw.append(s+b1[i])
    h=[]
    for a in raw:
        v=max(-4*Q,min(4*Q,a)); idx=((v+4*Q)*128)//Q
        h.append(lut[idx])
    z=[]
    for o in range(len(W2)):
        s=b2[o]
        for i in range(len(h)): s+=qb.bq_mul(W2[o][i],h[i])
        z.append(s)
    return z

def main():
    t0=time.time(); checks={}; obs={}
    DESC=(1,0,1); N=6; NR=6
    rng=random.Random(9700); raw_rules=[hc.gen_rule(rng,N) for _ in range(NR)]
    rules=[(r,DESC) for r in raw_rules]
    # tasks same as v0097
    tasks=[]
    for start in range(1<<N):
        for goal in range(N):
            if (start>>goal)&1: continue
            dist={start:0}; par={start:None}; q=deque([start]); found=None
            while q:
                u=q.popleft(); d=dist[u]
                if (u>>goal)&1: found=u; break
                if d>=5: continue
                for ri,(rule,desc) in enumerate(rules):
                    v=hc.oracle_next(u,rule,desc)
                    if v!=u and v not in dist:
                        dist[v]=d+1; par[v]=(u,ri); q.append(v)
            if found is not None and 3<=dist[found]<=5:
                path=[]; cur=found
                while par[cur] is not None:
                    pv,ri=par[cur]; path.append(ri); cur=pv
                path.reverse(); tasks.append((start,goal,path))
    tasks.sort(key=lambda t:(len(t[2]),t[0],t[1]))
    obs['n_tasks']=len(tasks); obs['oracle_mean']=sum(len(t[2]) for t in tasks)/len(tasks)
    # write solver tasks/rules data
    rule_data=[[[p for p in range(N) if (r[0]>>p)&1], r[2], r[1]] for r in raw_rules]
    lines=['(define S-RULES (list']
    for r in rule_data:
        lines.append('  (list '+fmt_list(r[0])+' '+str(r[1])+' '+str(r[2])+')')
    lines.append('))')
    lines.append('(define S-TASKS (list')
    for pid,(start,goal,path) in enumerate(tasks):
        lines.append('  (list '+str(pid)+' '+str(start)+' '+str(goal)+')')
    lines.append('))')
    data_path=ROOT/'data/solver_tasks_0098.l'; data_path.write_text('\n'.join(lines)+'\n')
    script=ROOT/'out/tmp_solver_run.l'; script.write_text('(s-run)\n')
    def run_maru(outname):
        files=[str(MARU/l.strip()) for l in (MARU/'channel.lst').read_text().splitlines() if l.strip()]
        cmd=[str(MARU/'runtime/maru-socket')]+files+[
            str(ROOT/'src/neurosym/horn_q16.l'),
            str(ROOT/'data/horn_cond_q16_data_0097.l'),
            str(ROOT/'src/neurosym/horn_cond_kernel.l'),
            str(ROOT/'src/neurosym/horn_solver.l'),
            str(data_path),
            str(script)]
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=240,cwd=str(ROOT),errors='replace')
        out=(p.stdout or '')+(p.stderr or ''); (OUT/outname).write_text(out); return p.returncode,out
    rc1,out1=run_maru('solver_run1.txt'); rc2,out2=run_maru('solver_run2.txt')
    rows={}
    for m in re.finditer(r'@@SOLVER-ROW \(solver (\d+) (\d+) (\d+) (\d+)\s*([^)]*)\)@@',out1):
        pid=int(m.group(1)); rest=m.group(5).strip()
        plan=[int(x) for x in rest.split()] if rest else []
        rows[pid]={'checks':int(m.group(2)),'ok':int(m.group(3)),'reason':int(m.group(4)),'plan':plan}
    obs['n_rows']=len(rows)
    checks['maru_rc_rows']=(rc1==0 and len(rows)==len(tasks))
    # verify each plan independently with Python oracle + kernel
    py_ok=0; py_checks=0; py_match_oracle=0; plan_match_ref=0
    # Python Q16 reference graph/plans same as v0097
    W=json.loads((ROOT/'data/gated_seed9601.json').read_text())
    W1f=W['W1']; b1f=W['b1']; W2f=W['W2']; b2f=W['b2']
    W1=[[q16(v) for v in row] for row in W1f]; b1=[q16(v) for v in b1f]
    W2=[[q16(v) for v in row] for row in W2f]; b2=[q16(v) for v in b2f]; lut=make_lut()
    def pred_q(st,ri):
        ns=0
        for j in range(N):
            x=[int(v) for v in hc.feat(st,raw_rules[ri],DESC,j,'gated')]
            z=forward_q16(x,W1,b1,W2,b2,lut)
            if max(range(2),key=lambda k:z[k])==1: ns|=1<<j
        return ns
    mg={st:{ri:pred_q(st,ri) for ri in range(NR)} for st in range(64)}
    # Python Q16 kernel-gated plans reference using hc.kernel_plan logic on mg
    def py_plan(start,goal):
        cur=start; attempts=[]; ck=0; bad=set()
        def bfs(u0):
            if (u0>>goal)&1: return []
            par={u0:(None,None)}; q=deque([u0])
            while q:
                u=q.popleft()
                if (u>>goal)&1: break
                for ri in range(NR):
                    if (u,ri) in bad: continue
                    v=mg[u][ri]
                    if v==u: continue
                    if v not in par: par[v]=(u,ri); q.append(v)
            target=None
            for u in par:
                if (u>>goal)&1: target=u; break
            if target is None: return None
            path=[]; v=target
            while v!=u0:
                pv,ri=par[v]; path.append(ri); v=pv
            return list(reversed(path))
        while not ((cur>>goal)&1) and ck<10:
            p=bfs(cur)
            if p is None: return {'status':'abstain','plan':attempts,'checks':ck}
            ri=p[0]; ok,ns=hc.kernel_apply(cur,raw_rules[ri],DESC); ck+=1; attempts.append(ri)
            if not ok: bad.add((cur,ri)); continue
            if mg[cur][ri]!=ns: bad.add((cur,ri))
            cur=ns
        if (cur>>goal)&1: return {'status':'success','plan':attempts,'checks':ck}
        return {'status':'abstain','plan':attempts,'checks':ck}
    for pid,(start,goal,path) in enumerate(tasks):
        rec=rows.get(pid)
        if rec is None: continue
        # oracle replay
        cur=start; valid=True; ck=0
        for ri in rec['plan']:
            ck+=1; ns=hc.oracle_next(cur,raw_rules[ri],DESC)
            if ns==cur: valid=False
            cur=ns
        goal_ok=((cur>>goal)&1) and valid
        if goal_ok: py_ok+=1; py_checks+=rec['checks']
        if rec['ok']==1 and rec['checks']==len(path) and goal_ok: py_match_oracle+=1
        ref=py_plan(start,goal)
        if rec['plan']==ref['plan']: plan_match_ref+=1
    obs['py_ok']=py_ok; obs['py_checks_mean']=py_checks/max(1,py_ok); obs['py_match_oracle']=py_match_oracle; obs['plan_match_ref']=plan_match_ref
    checks['all_py_verified']=py_ok==len(tasks)
    checks['maru_all_ok']=all(rows.get(pid,{}).get('ok',0)==1 for pid in range(len(tasks)))
    checks['checks_equal_oracle']=all(rows.get(pid,{}).get('checks')==len(tasks[pid][2]) for pid in range(len(tasks)))
    checks['py_replay_checks']=(py_ok==len(tasks) and abs(obs['py_checks_mean']-obs['oracle_mean'])<1e-9)
    checks['plans_match_python_q16']=(plan_match_ref==len(tasks))
    checks['deterministic']=(rc2==0 and out1==out2)
    # manifest
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    schema={'architecture':'Single-runtime Maru solver: Q16 model forward graph build + BFS shortest plan inside Maru + condition kernel verification; no Python planner',
            'theory_seed':9700,'N':N,'n_rules':NR,'desc':list(DESC),'n_tasks':len(tasks),'oracle_mean':obs['oracle_mean']}
    manifest={'version':'neurosym_v0.0098','runtime':'maru_v0.0029 single-runtime Q16+BFS+kernel',
      'weights_data':{'path':'data/horn_cond_q16_data_0097.l','sha256':sha(ROOT/'data/horn_cond_q16_data_0097.l')},
      'tasks_data':{'path':'data/solver_tasks_0098.l','sha256':sha(data_path),'bytes':data_path.stat().st_size},
      'solver_source_sha256':sha(ROOT/'src/neurosym/horn_solver.l'),
      'q16_source_sha256':sha(ROOT/'src/neurosym/horn_q16.l'),
      'kernel_source_sha256':sha(ROOT/'src/neurosym/horn_cond_kernel.l'),
      'bench_sha256':sha(ROOT/'tools/run_horn_solver_bench.py'),
      'feature_schema':schema,'feature_schema_sha256':sha_obj(schema)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'horn_solver_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=all([manifest['weights_data']['sha256']==sha(ROOT/'data/horn_cond_q16_data_0097.l'),
      manifest['tasks_data']['sha256']==sha(data_path),manifest['solver_source_sha256']==sha(ROOT/'src/neurosym/horn_solver.l'),
      manifest['q16_source_sha256']==sha(ROOT/'src/neurosym/horn_q16.l'),
      manifest['kernel_source_sha256']==sha(ROOT/'src/neurosym/horn_cond_kernel.l'),
      manifest['bench_sha256']==sha(ROOT/'tools/run_horn_solver_bench.py'),
      manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'})])
    ok=all(v is True for v in checks.values()); obs['elapsed_s']=round(time.time()-t0,2)
    audit={'version':'neurosym_v0.0098','runtime':'maru_v0.0029 single-runtime Q16+BFS+kernel','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'horn_solver_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSSOLVE checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSSOLVE rows',len(rows),'py_ok',py_ok,'py_match_oracle',py_match_oracle,'plan_match_ref',plan_match_ref,'elapsed',obs['elapsed_s'])
    print('G-NS-HORN-SOLVER-0098','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
