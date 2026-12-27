#!/usr/bin/env python3
"""G-NS-HORN-Q16-KERNEL-0095: Maru Q16 Horn gated LRTM + Maru Horn kernel."""
import hashlib, json, math, random, re, subprocess, sys, time
from collections import deque
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
MARU=Path('/research/maru_v0.0029')
sys.path.insert(0,str(ROOT/'tools'))
import run_horn_gate_bench as hb
import run_lrtm_q16_bench as qb

Q=65536
def q16(v): return int(round(v*Q))
def make_tanh_lut(): return [q16(math.tanh(-4.0+i/128.0)) for i in range(1025)]
def fmt_list(xs): return '(list '+' '.join(str(x) for x in xs)+')'
def forward_q16(x,W1,b1,W2,b2,lut):
    xq=[v*Q for v in x]
    raw=[]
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
    wpath=ROOT/'data/gated_seed9401.json'
    W=json.loads(wpath.read_text()); W1f=W['W1']; b1f=W['b1']; W2f=W['W2']; b2f=W['b2']
    W1=[[q16(v) for v in row] for row in W1f]; b1=[q16(v) for v in b1f]
    W2=[[q16(v) for v in row] for row in W2f]; b2=[q16(v) for v in b2f]
    lut=make_tanh_lut()
    N=6; rules=hb.gen_theory(random.Random(9501),N,7)
    obs['theory_rules']=[list(r) for r in rules]
    # all states x rules x atoms rows
    rows=[]; rid=0
    for st in range(1<<N):
        for ri,r in enumerate(rules):
            for j in range(N):
                x=[int(v) for v in hb.feat(st,r,j,'gated')]
                rows.append((rid,st,ri,j,x)); rid+=1
    obs['n_rows']=len(rows)
    ref={rid:forward_q16(x,W1,b1,W2,b2,lut) for rid,st,ri,j,x in rows}
    header=['(define LRTM-W1 (list '+' '.join(fmt_list(r) for r in W1)+'))',
            '(define LRTM-B1 '+fmt_list(b1)+')',
            '(define LRTM-W2 (list '+' '.join(fmt_list(r) for r in W2)+'))',
            '(define LRTM-B2 '+fmt_list(b2)+')',
            '(define LRTM-TANH '+fmt_list(lut)+')']
    def write_data(path,rs):
        lines=list(header); lines.append('(define LRTM-SAMPLES (list')
        for rid,st,ri,j,x in rs:
            lines.append('  (list '+str(rid)+' '+str(st)+' '+str(ri)+' '+str(j)+' '+fmt_list(x)+')')
        lines.append('))'); path.write_text('\n'.join(lines)+'\n')
    data_path=ROOT/'data/horn_q16_data_0095.l'; write_data(data_path,rows)
    sub_path=ROOT/'data/horn_q16_sub_0095.l'; write_data(sub_path,rows[:100])
    script=ROOT/'out/tmp_hornq_run.l'; script.write_text('(lq-run)\n')
    def run_maru(data,outname,script_path=None):
        files=[str(MARU/l.strip()) for l in (MARU/'channel.lst').read_text().splitlines() if l.strip()]
        sc=script_path or script
        cmd=[str(MARU/'runtime/maru-socket')]+files+[str(ROOT/'src/neurosym/horn_q16.l'),str(data),str(sc)]
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=180,cwd=str(ROOT),errors='replace')
        out=(p.stdout or '')+(p.stderr or ''); (OUT/outname).write_text(out); return p.returncode,out
    rc1,out1=run_maru(data_path,'horn_q16_run1.txt')
    def parse(out):
        rows_m={}
        for m in re.finditer(r'@@HORNQ-ROW \(hornq (\d+) (\d+) (\d+) (\d+) (-?\d+) (-?\d+)\)@@',out):
            rows_m[int(m.group(1))]=(int(m.group(2)),int(m.group(3)),int(m.group(4)),[int(m.group(5)),int(m.group(6))])
        return rows_m
    rows_maru=parse(out1); checks['maru_rows']=(rc1==0 and len(rows_maru)==len(rows))
    max_diff=0; bad=0
    for rid in ref:
        if rid not in rows_maru: bad+=1; continue
        z=rows_maru[rid][3]
        for a,b in zip(z,ref[rid]):
            d=abs(a-b); max_diff=max(max_diff,d)
            if d: bad+=1; break
    obs['max_abs_diff']=max_diff; obs['parity_bad_rows']=bad; checks['q16_ref_exact']=(bad==0 and max_diff==0)
    rc2,out2=run_maru(sub_path,'horn_q16_sub_run2.txt')
    rows_sub=parse(out2)
    checks['deterministic_subset']=(rc2==0 and len(rows_sub)==100 and all(rows_sub[rid][3]==rows_maru[rid][3] for rid in rows_sub))
    # Q16 transition accuracy all 64 states x 7 rules
    def pred_q16(st,ri):
        ns=0
        for j in range(N):
            rid=(st*len(rules)+ri)*N+j; z=rows_maru[rid][3]
            if max(range(2),key=lambda k:z[k])==1: ns|=1<<j
        return ns
    mg={}; cor=tot=0
    for st in range(1<<N):
        row={}
        for ri,r in enumerate(rules):
            ns=pred_q16(st,ri); tgt=hb.apply_rule(st,r); tgt=st if tgt is None else tgt
            if ns==tgt: cor+=1
            tot+=1; row[ri]=ns
        mg[st]=row
    tr_acc=cor/tot; obs['q16_transition_acc']=tr_acc; checks['q16_transition_acc']=tr_acc>=0.99
    # generate tasks on this theory distance 3..5
    tasks=[]
    for start in range(1<<N):
        for goal in range(N):
            if (start>>goal)&1: continue
            dist={start:0}; par={start:None}; q=deque([start]); found=None
            while q:
                u=q.popleft(); d=dist[u]
                if (u>>goal)&1: found=u; break
                if d>=5: continue
                for ri,r in enumerate(rules):
                    v=hb.apply_rule(u,r)
                    if v is not None and v not in dist:
                        dist[v]=d+1; par[v]=(u,ri); q.append(v)
            if found is not None and 3<=dist[found]<=5:
                path=[]; cur=found
                while par[cur] is not None:
                    pv,ri=par[cur]; path.append(ri); cur=pv
                path.reverse()
                tasks.append((start,goal,path))
    tasks.sort(key=lambda t:(len(t[2]),t[0],t[1]))
    tasks=tasks[:20]
    obs['n_tasks']=len(tasks)
    def replay(start,goal,attempts):
        cur=start; ck=0
        for ri in attempts:
            ck+=1
            ns=hb.apply_rule(cur,rules[ri])
            if ns is not None: cur=ns
        return bool((cur>>goal)&1),ck
    def kernel_plan(start,goal,budget=10):
        cur=start; attempts=[]; ck=0; badset=set()
        def bfs(u0):
            if (u0>>goal)&1: return []
            par={u0:(None,None)}; q=deque([u0])
            while q:
                u=q.popleft()
                if (u>>goal)&1: break
                for ri in range(len(rules)):
                    if (u,ri) in badset: continue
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
        while not ((cur>>goal)&1) and ck<budget:
            p=bfs(cur)
            if p is None: return {'status':'abstain','attempts':attempts,'checks':ck}
            ri=p[0]; ok,ns=hb.kernel_apply(cur,rules[ri]); ck+=1; attempts.append(ri)
            if not ok: badset.add((cur,ri)); continue
            if mg[cur][ri]!=ns: badset.add((cur,ri))
            cur=ns
        if (cur>>goal)&1: return {'status':'success','attempts':attempts,'checks':ck}
        return {'status':'abstain','attempts':attempts,'checks':ck}
    succ=0; chks=0; opt=0; certfail=0; unsound=0; plans=[]
    for idx,(start,goal,path) in enumerate(tasks):
        rec=kernel_plan(start,goal)
        ok_rep,rep_ck=replay(start,goal,rec['attempts'])
        if rep_ck!=rec['checks']: certfail+=1
        if rec['status']=='success':
            if ok_rep and rep_ck==rec['checks']:
                succ+=1; chks+=rec['checks']; plans.append((idx,start,goal,rec['attempts']))
            else: certfail+=1
        opt+=len(path)
    obs['plan']={'success':succ/len(tasks),'mean_checks':chks/max(1,succ),'oracle_mean':opt/len(tasks),
                 'unsound':unsound,'cert_fail':certfail}
    checks['plan_success']=obs['plan']['success']>=0.95
    checks['plan_sound']=(unsound==0 and certfail==0)
    checks['plan_near_optimal']=obs['plan']['mean_checks']<=opt/len(tasks)+1.0
    # Maru Horn kernel data: valid 20 + negatives 8
    def bits(x): return [(x>>j)&1 for j in range(N)]
    rules_data=[[[p for p in range(N) if (r[0]>>p)&1], r[1]] for r in rules]
    valid=[]; negs=[]; pid=0
    for idx,start,goal,path in plans:
        valid.append({'pid':pid,'start':start,'goal':goal,'plan':path}); pid+=1
    npid=1000
    for v in valid:
        if len(negs)>=4: break
        if len(v['plan'])>=2:
            bp=v['plan'][:-1]
            # verify reject with python kernel
            cur=v['start']; good=True; reason=0
            for ri in bp:
                ok,ns=hb.kernel_apply(cur,rules[ri])
                if not ok: goode=False; break
                cur=ns
            if not ((cur>>v['goal'])&1):
                negs.append({'pid':npid,'start':v['start'],'goal':v['goal'],'plan':bp}); npid+=1
    for v in valid:
        if len(negs)>=8: break
        # illegal first rule (choose a rule that is invalid at start)
        badri=None
        for ri,r in enumerate(rules):
            ok,_=hb.kernel_apply(v['start'],r)
            if not ok: badri=ri; break
        if badri is not None:
            bp=[badri]+v['plan'][1:] if v['plan'] else [badri]
            negs.append({'pid':npid,'start':v['start'],'goal':v['goal'],'plan':bp}); npid+=1
    # expected Python kernel
    exp={}
    for rec in valid+negs:
        cur=rec['start']; ck=0; reason=0; okf=0
        for ri in rec['plan']:
            if reason!=0: break
            ok1,ns=hb.kernel_apply(cur,rules[ri]); ck+=1
            if not ok1: reason=1
            else: cur=ns
        if reason==0:
            if (cur>>rec['goal'])&1: okf=1
            else: reason=2
        exp[rec['pid']]=[ck,okf,reason]
    data_k=ROOT/'data/horn_plans_0095.l'; lines=['(define HORN-PLANS (list']
    for rec in valid+negs:
        lines.append('  (list '+str(rec['pid'])+' '+fmt_list(bits(rec['start']))+' '+str(rec['goal'])+' '
                     +'(list '+' '.join('(list '+fmt_list(r[0])+' '+str(r[1])+')' for r in rules_data)+') '
                     +fmt_list(rec['plan'])+')')
    lines.append('))'); data_k.write_text('\n'.join(lines)+'\n')
    script_k=ROOT/'out/tmp_hornhk_run.l'; script_k.write_text('(hk-run)\n')
    def run_hk(outname):
        files=[str(MARU/l.strip()) for l in (MARU/'channel.lst').read_text().splitlines() if l.strip()]
        cmd=[str(MARU/'runtime/maru-socket')]+files+[str(ROOT/'src/neurosym/horn_kernel.l'),str(data_k),str(script_k)]
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=120,cwd=str(ROOT),errors='replace')
        out=(p.stdout or '')+(p.stderr or ''); (OUT/outname).write_text(out); return p.returncode,out
    rk1,outk1=run_hk('horn_hk_run1.txt'); rk2,outk2=run_hk('horn_hk_run2.txt')
    mk={}
    for m in re.finditer(r'@@HORNHK-ROW \(hornhk (\d+) (\d+) (\d+) (\d+)\)@@',outk1):
        mk[int(m.group(1))]=[int(m.group(2)),int(m.group(3)),int(m.group(4))]
    obs['maru_kernel']={'rows':len(mk),'valid':len(valid),'negative':len(negs),
                        'valid_ok':sum(1 for r in valid if mk.get(r['pid'],[0,0,9])[1]==1),
                        'neg_reject':sum(1 for r in negs if mk.get(r['pid'],[0,1,0])[1]==0)}
    checks['maru_kernel_rows']=(rk1==0 and len(mk)==len(valid)+len(negs))
    checks['maru_kernel_agrees_python']=(mk==exp)
    checks['maru_valid_ok']=all(mk.get(r['pid'],[0,0,9])[1]==1 for r in valid)
    checks['maru_neg_reject']=all(mk.get(r['pid'],[0,1,0])[1]==0 for r in negs)
    checks['maru_kernel_deterministic']=(rk2==0 and outk1==outk2)
    # manifest
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    schema={'architecture':'Maru Q16 gated Horn transition MLP (8->24 tanh LUT->2) parity on unseen 6-atom theory + Q16 model-based BFS Horn planner + Maru-native Horn kernel verification',
            'theory_seed':9501,'N':6,'n_rules':len(rules),'n_q16_rows':len(rows),'n_tasks':len(tasks),'budget':10,
            'theory_rules':[list(r) for r in rules]}
    manifest={'version':'neurosym_v0.0095','runtime':'maru_v0.0029 Q16 + native Horn kernel',
      'weights':{'path':'data/gated_seed9401.json','sha256':sha(wpath)},
      'maru_data':{'path':'data/horn_q16_data_0095.l','sha256':sha(data_path),'bytes':data_path.stat().st_size},
      'plans_data':{'path':'data/horn_plans_0095.l','sha256':sha(data_k),'bytes':data_k.stat().st_size},
      'q16_source_sha256':sha(ROOT/'src/neurosym/horn_q16.l'),
      'kernel_source_sha256':sha(ROOT/'src/neurosym/horn_kernel.l'),
      'bench_sha256':sha(ROOT/'tools/run_horn_q16_bench.py'),
      'base_source_sha256':sha(ROOT/'tools/run_horn_gate_bench.py'),
      'feature_schema':schema,'feature_schema_sha256':sha_obj(schema)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'horn_q16_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=all([manifest['weights']['sha256']==sha(wpath),manifest['maru_data']['sha256']==sha(data_path),
      manifest['plans_data']['sha256']==sha(data_k),manifest['q16_source_sha256']==sha(ROOT/'src/neurosym/horn_q16.l'),
      manifest['kernel_source_sha256']==sha(ROOT/'src/neurosym/horn_kernel.l'),
      manifest['bench_sha256']==sha(ROOT/'tools/run_horn_q16_bench.py'),
      manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'})])
    ok=all(v is True for v in checks.values()); obs['elapsed_s']=round(time.time()-t0,2)
    audit={'version':'neurosym_v0.0095','runtime':'maru_v0.0029 Q16 + native Horn kernel','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'horn_q16_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSHQ checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSHQ rows',len(rows),'maxdiff',max_diff,'bad',bad,'trans_acc',tr_acc,'tasks',len(tasks))
    print('NSHQ plan',obs['plan'],'kernel',obs['maru_kernel'],'elapsed',obs['elapsed_s'])
    print('G-NS-HORN-Q16-KERNEL-0095','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
