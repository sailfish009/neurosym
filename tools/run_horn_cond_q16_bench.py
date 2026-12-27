#!/usr/bin/env python3
"""G-NS-HORN-COND-Q16-0097: Maru Q16 condition-gated Horn + kernel."""
import hashlib, json, math, random, re, subprocess, sys, time
from collections import deque
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
MARU=Path('/research/maru_v0.0029')
sys.path.insert(0,str(ROOT/'tools'))
import run_horn_cond_bench as hc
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
    wpath=ROOT/'data/gated_seed9601.json'
    W=json.loads(wpath.read_text()); W1f=W['W1']; b1f=W['b1']; W2f=W['W2']; b2f=W['b2']
    W1=[[q16(v) for v in row] for row in W1f]; b1=[q16(v) for v in b1f]
    W2=[[q16(v) for v in row] for row in W2f]; b2=[q16(v) for v in b2f]
    lut=make_tanh_lut()
    # test theory
    DESC=(1,0,1); N=6
    rng=random.Random(9700); raw_rules=[hc.gen_rule(rng,N) for _ in range(6)]
    rules=[(r,DESC) for r in raw_rules]
    obs['theory_rules']=[list(r) for r in raw_rules]; obs['desc']=list(DESC)
    # Q16 rows: states x rules x atoms
    rows=[]; rid=0
    for st in range(1<<N):
        for ri,(rule,desc) in enumerate(rules):
            for j in range(N):
                x=[int(v) for v in hc.feat(st,rule,desc,j,'gated')]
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
    data_path=ROOT/'data/horn_cond_q16_data_0097.l'; write_data(data_path,rows)
    sub_path=ROOT/'data/horn_cond_q16_sub_0097.l'; write_data(sub_path,rows[:100])
    script=ROOT/'out/tmp_hqc_run.l'; script.write_text('(lq-run)\n')
    def run_q(data,outname):
        files=[str(MARU/l.strip()) for l in (MARU/'channel.lst').read_text().splitlines() if l.strip()]
        cmd=[str(MARU/'runtime/maru-socket')]+files+[str(ROOT/'src/neurosym/horn_q16.l'),str(data),str(script)]
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=180,cwd=str(ROOT),errors='replace')
        out=(p.stdout or '')+(p.stderr or ''); (OUT/outname).write_text(out); return p.returncode,out
    rc1,out1=run_q(data_path,'horn_cond_q16_run1.txt')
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
    obs['max_abs_diff']=max_diff; obs['parity_bad_rows']=bad
    checks['q16_ref_exact']=(bad==0 and max_diff==0)
    rc2,out2=run_q(sub_path,'horn_cond_q16_sub_run2.txt')
    rows_sub=parse(out2)
    checks['deterministic_subset']=(rc2==0 and len(rows_sub)==100 and all(rows_sub[rid][3]==rows_maru[rid][3] for rid in rows_sub))
    # Q16 transition accuracy + model graph
    def pred_q(st,ri):
        ns=0
        for j in range(N):
            rid=(st*len(rules)+ri)*N+j; z=rows_maru[rid][3]
            if max(range(2),key=lambda k:z[k])==1: ns|=1<<j
        return ns
    mg={}; cor=tot=0
    for st in range(1<<N):
        row={}
        for ri,(rule,desc) in enumerate(rules):
            ns=pred_q(st,ri); tgt=hc.oracle_next(st,rule,desc)
            if ns==tgt: cor+=1
            tot+=1; row[ri]=ns
        mg[st]=row
    tr_acc=cor/tot; obs['q16_transition_acc']=tr_acc; checks['q16_transition_acc']=tr_acc>=0.99
    # tasks distance 3..5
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
    obs['n_tasks']=len(tasks)
    def replay(start,goal,attempts):
        cur=start; ck=0
        for ri in attempts:
            ck+=1; cur=hc.oracle_next(cur,raw_rules[ri],DESC)
        return bool((cur>>goal)&1),ck
    # kernel-gated planner using Q16 graph
    def plan_q16(start,goal,budget=10):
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
            ri=p[0]; ok,ns=hc.kernel_apply(cur,raw_rules[ri],DESC); ck+=1; attempts.append(ri)
            if not ok: badset.add((cur,ri)); continue
            if mg[cur][ri]!=ns: badset.add((cur,ri))
            cur=ns
        if (cur>>goal)&1: return {'status':'success','attempts':attempts,'checks':ck}
        return {'status':'abstain','attempts':attempts,'checks':ck}
    succ=chks=opt=abst=certfail=0; plans=[]
    for idx,(start,goal,path) in enumerate(tasks):
        rec=plan_q16(start,goal)
        ok_rep,rep_ck=replay(start,goal,rec['attempts'])
        if rep_ck!=rec['checks']: certfail+=1
        if rec['status']=='success':
            if ok_rep and rep_ck==rec['checks']: succ+=1; chks+=rec['checks']; plans.append((idx,start,goal,rec['attempts']))
            else: certfail+=1
        else: abst+=1
        opt+=len(path)
    obs['plan']={'success':succ/len(tasks),'mean_checks':chks/max(1,succ),'oracle_mean':opt/len(tasks),'unsound':0,'cert_fail':certfail}
    checks['plan_success']=obs['plan']['success']>=0.95
    checks['plan_sound']=(certfail==0)
    checks['plan_near_optimal']=obs['plan']['mean_checks']<=opt/len(tasks)+1.0
    # flat baseline trained same seed9601 on same v0096 train data
    train_all=hc.make_training_samples(); mf=hc.train_model(9601,'flat',train_all['flat'])
    fsucc=0; flat_opt=0
    for start,goal,path in tasks:
        rec=hc.kernel_plan(mf,start,goal,raw_rules,DESC,N,'flat')
        if rec['status']=='success': fsucc+=1
        flat_opt+=len(path)
    obs['flat']={'success':fsucc/len(tasks),'oracle_mean':flat_opt/len(tasks)}
    checks['gated_beats_flat']=(obs['plan']['success']-obs['flat']['success'])>=0.30
    # Maru condition kernel valid 12 + neg 8
    def bits(x): return [(x>>j)&1 for j in range(N)]
    rule_data=[[[p for p in range(N) if (r[0]>>p)&1], r[2], r[1]] for r in raw_rules]
    valid=[]; negs=[]; pid=0
    for idx,start,goal,path in plans:
        valid.append({'pid':pid,'start':start,'goal':goal,'plan':path}); pid+=1
    npid=1000
    for v in valid:
        if len(negs)>=4: break
        if len(v['plan'])>=2:
            bp=v['plan'][:-1]; cur=v['start']; good=True
            for ri in bp:
                ok,ns=hc.kernel_apply(cur,raw_rules[ri],DESC)
                if not ok: good=False; break
                cur=ns
            if not ((cur>>v['goal'])&1):
                negs.append({'pid':npid,'start':v['start'],'goal':v['goal'],'plan':bp}); npid+=1
    for v in valid:
        if len(negs)>=8: break
        badri=None
        for ri,r in enumerate(raw_rules):
            ok,_=hc.kernel_apply(v['start'],r,DESC)
            if not ok: badri=ri; break
        if badri is not None:
            bp=[badri]+v['plan'][1:] if v['plan'] else [badri]
            negs.append({'pid':npid,'start':v['start'],'goal':v['goal'],'plan':bp}); npid+=1
    exp={}
    for rec in valid+negs:
        cur=rec['start']; ck=0; reason=0; okf=0
        for ri in rec['plan']:
            if reason!=0: break
            ok1,ns=hc.kernel_apply(cur,raw_rules[ri],DESC); ck+=1
            if not ok1: reason=1
            else: cur=ns
        if reason==0:
            if (cur>>rec['goal'])&1: okf=1
            else: reason=2
        exp[rec['pid']]=[ck,okf,reason]
    data_k=ROOT/'data/horn_cond_plans_0097.l'; lines=['(define HKC-PLANS (list']
    for rec in valid+negs:
        lines.append('  (list '+str(rec['pid'])+' '+fmt_list(bits(rec['start']))+' '+str(rec['goal'])+' '
                     +'(list '+' '.join('(list '+fmt_list(r[0])+' '+str(r[1])+' '+str(r[2])+')' for r in rule_data)+') '
                     +fmt_list(rec['plan'])+')')
    lines.append('))'); data_k.write_text('\n'.join(lines)+'\n')
    script_k=ROOT/'out/tmp_hkcond_run.l'; script_k.write_text('(hk-run)\n')
    def run_k(outname):
        files=[str(MARU/l.strip()) for l in (MARU/'channel.lst').read_text().splitlines() if l.strip()]
        cmd=[str(MARU/'runtime/maru-socket')]+files+[str(ROOT/'src/neurosym/horn_cond_kernel.l'),str(data_k),str(script_k)]
        p=subprocess.run(cmd,capture_output=True,text=True,timeout=120,cwd=str(ROOT),errors='replace')
        out=(p.stdout or '')+(p.stderr or ''); (OUT/outname).write_text(out); return p.returncode,out
    rk1,outk1=run_k('hkcond_run1.txt'); rk2,outk2=run_k('hkcond_run2.txt')
    mk={}
    for m in re.finditer(r'@@HKC-ROW \(hkc (\d+) (\d+) (\d+) (\d+)\)@@',outk1):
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
    schema={'architecture':'Maru Q16 condition-gated Horn LRTM (16->24 tanh LUT->2) parity on unseen 6-atom theory desc(1,0,1) + Q16 BFS planning + Maru condition kernel verification',
            'theory_seed':9700,'N':6,'n_rules':len(rules),'desc':list(DESC),'n_q16_rows':len(rows),'n_tasks':len(tasks),'budget':10,
            'rules':[list(r) for r in raw_rules]}
    manifest={'version':'neurosym_v0.0097','runtime':'maru_v0.0029 Q16 + native condition kernel',
      'weights':{'path':'data/gated_seed9601.json','sha256':sha(wpath)},
      'maru_data':{'path':'data/horn_cond_q16_data_0097.l','sha256':sha(data_path),'bytes':data_path.stat().st_size},
      'plans_data':{'path':'data/horn_cond_plans_0097.l','sha256':sha(data_k),'bytes':data_k.stat().st_size},
      'q16_source_sha256':sha(ROOT/'src/neurosym/horn_q16.l'),
      'kernel_source_sha256':sha(ROOT/'src/neurosym/horn_cond_kernel.l'),
      'bench_sha256':sha(ROOT/'tools/run_horn_cond_q16_bench.py'),
      'base_source_sha256':sha(ROOT/'tools/run_horn_cond_bench.py'),
      'feature_schema':schema,'feature_schema_sha256':sha_obj(schema)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'horn_cond_q16_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=all([manifest['weights']['sha256']==sha(wpath),manifest['maru_data']['sha256']==sha(data_path),
      manifest['plans_data']['sha256']==sha(data_k),manifest['q16_source_sha256']==sha(ROOT/'src/neurosym/horn_q16.l'),
      manifest['kernel_source_sha256']==sha(ROOT/'src/neurosym/horn_cond_kernel.l'),
      manifest['bench_sha256']==sha(ROOT/'tools/run_horn_cond_q16_bench.py'),
      manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'})])
    ok=all(v is True for v in checks.values()); obs['elapsed_s']=round(time.time()-t0,2)
    audit={'version':'neurosym_v0.0097','runtime':'maru_v0.0029 Q16 + native condition kernel','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'horn_cond_q16_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSHCQ checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSHCQ rows',len(rows),'maxdiff',max_diff,'bad',bad,'trans_acc',tr_acc,'tasks',len(tasks))
    print('NSHCQ plan',obs['plan'],'flat',obs['flat'],'kernel',obs['maru_kernel'],'elapsed',obs['elapsed_s'])
    print('G-NS-HORN-COND-Q16-0097','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
