#!/usr/bin/env python3
"""G-NS-KERNEL-GATE-0091: kernel-gated replanning + sound abstention under model corruption."""
import hashlib, json, random, sys, time
from collections import deque
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'tools'))
import run_transfer_bench as tb

P_VALUES=[0.0,0.005,0.01,0.02,0.05]
SEEDS=[9101,9102,9103,9104,9105]
BUDGET=30
STATES,SIDX=tb.get_states(5); N=len(STATES); NA=len(tb.ACTIONS)
DMAT,_=tb.all_pairs(5)

def make_pairs():
    rng=random.Random(8700); ood=[]
    while len(ood)<40:
        s=rng.randrange(N); g=rng.randrange(N); d=DMAT[s][g]
        if 12<=d<=20: ood.append((s,g,d))
    return ood
PAIRS=make_pairs()

def build_truth():
    truth={}
    for sid,st in enumerate(STATES):
        for ai,a in enumerate(tb.ACTIONS):
            ns=tb.oracle_next(st,a); valid=ns is not None
            truth[(sid,ai)]=(valid, SIDX[ns] if valid else sid)
    return truth
TRUTH=build_truth()

def corrupt_graph(seed,p):
    rr=random.Random(seed); mg={}
    for sid in range(N):
        row={}
        for ai in range(NA):
            valid,nx=TRUTH[(sid,ai)]; pred=nx
            if rr.random()<p:
                while True:
                    cand=rr.randrange(N)
                    if cand!=nx: pred=cand; break
            row[ai]=pred
        mg[sid]=row
    return mg

def model_bfs(mg,start,goal,bad=None):
    if start==goal: return []
    par={start:(None,None)}; q=deque([start])
    while q:
        u=q.popleft()
        if u==goal: break
        for ai in range(NA):
            if bad and (u,ai) in bad: continue
            v=mg[u][ai]
            if v==u: continue
            if v not in par:
                par[v]=(u,ai); q.append(v)
    if goal not in par: return None
    plan=[]; cur=goal
    while cur!=start:
        prev,ai=par[cur]; plan.append(ai); cur=prev
    plan.reverse(); return plan

def replay_certificate(start,goal,attempts):
    """Independent certificate replay using separate oracle_next (not kernel_step)."""
    cur=STATES[start]; checks=0
    for ai in attempts:
        a=tb.ACTIONS[ai]; checks+=1
        ns=tb.oracle_next(cur,a)
        if ns is not None: cur=ns
    return cur==STATES[goal], checks

def run_model_only(mg,start,goal):
    plan=model_bfs(mg,start,goal)
    if plan is None:
        return {'status':'abstain','attempts':[],'checks':0,'claimed':False}
    return {'status':'success','attempts':plan,'checks':len(plan),'claimed':True}

def run_kernel_abort(mg,start,goal):
    plan=model_bfs(mg,start,goal)
    if plan is None:
        return {'status':'abstain','attempts':[],'checks':0,'claimed':False,'reason':'no_model_path'}
    cur=start; attempts=[]; checks=0
    for ai in plan:
        if checks>=BUDGET:
            return {'status':'abstain','attempts':attempts,'checks':checks,'claimed':False,'reason':'budget'}
        ok,ns=tb.kernel_step(STATES[cur],tb.ACTIONS[ai]); checks+=1; attempts.append(ai)
        if not ok:
            return {'status':'abstain','attempts':attempts,'checks':checks,'claimed':False,'reason':'illegal'}
        cur=SIDX[ns]
    if cur==goal:
        return {'status':'success','attempts':attempts,'checks':checks,'claimed':True,'reason':'ok'}
    return {'status':'abstain','attempts':attempts,'checks':checks,'claimed':False,'reason':'not_goal'}

def run_kernel_replan(mg,start,goal):
    cur=start; attempts=[]; checks=0; bad=set()
    while cur!=goal and checks<BUDGET:
        plan=model_bfs(mg,cur,goal,bad)
        if plan is None:
            return {'status':'abstain','attempts':attempts,'checks':checks,'claimed':False,'reason':'no_model_path'}
        ai=plan[0]
        ok,ns=tb.kernel_step(STATES[cur],tb.ACTIONS[ai]); checks+=1; attempts.append(ai)
        if not ok:
            bad.add((cur,ai)); continue
        if mg[cur][ai]!=SIDX[ns]:
            bad.add((cur,ai))
        cur=SIDX[ns]
    if cur==goal:
        return {'status':'success','attempts':attempts,'checks':checks,'claimed':True,'reason':'ok'}
    return {'status':'abstain','attempts':attempts,'checks':checks,'claimed':False,'reason':'budget'}

def evaluate_seed(seed):
    out={}
    for p in P_VALUES:
        mg=corrupt_graph(seed*1000+int(round(p*1e6)),p)
        stat={arm:{'claimed':0,'sound_success':0,'unsound':0,'verified_success':0,'abstain':0,'checks_sum':0,'cert_fail':0,'n':0} for arm in ['model_only','kernel_abort','kernel_replan']}
        for s,g,d in PAIRS:
            for arm,fn in [('model_only',run_model_only),('kernel_abort',run_kernel_abort),('kernel_replan',run_kernel_replan)]:
                rec=fn(mg,s,g)
                verified,checks=replay_certificate(s,g,rec['attempts'])
                if checks!=rec['checks']: stat[arm]['cert_fail']+=1
                if rec['claimed']:
                    stat[arm]['claimed']+=1
                    if verified: stat[arm]['sound_success']+=1
                    else: stat[arm]['unsound']+=1
                if rec['status']=='success':
                    if verified and checks==rec['checks']: stat[arm]['verified_success']+=1
                    else: stat[arm]['cert_fail']+=1
                if rec['status']=='abstain': stat[arm]['abstain']+=1
                stat[arm]['checks_sum']+=rec['checks']; stat[arm]['n']+=1
        out[str(p)]={arm:{k:(v/stat[arm]['n'] if k in ('claimed','sound_success','unsound','verified_success','abstain') else v)
                          for k,v in stat[arm].items()} for arm in stat}
        for arm in stat:
            out[str(p)][arm]['mean_checks']=stat[arm]['checks_sum']/stat[arm]['n']
    return out

def main():
    t0=time.time(); checks={}; obs={}
    # independent kernel/oracle agreement
    agree=0; tot=0
    for sid,st in enumerate(STATES):
        for ai,a in enumerate(tb.ACTIONS):
            ok,kn=tb.kernel_step(st,a); ns=tb.oracle_next(st,a)
            tot+=1
            if (ns is None)==(not ok) and (ns is None or ns==kn): agree+=1
    obs['kernel_oracle_agreement']=agree/tot; checks['kernel_oracle_agreement']=agree==tot
    seed_results=[evaluate_seed(sd) for sd in SEEDS]
    # aggregate across seeds
    agg={}
    for p in P_VALUES:
        agg[str(p)]={}
        for arm in ['model_only','kernel_abort','kernel_replan']:
            keys=['claimed','sound_success','unsound','verified_success','abstain','mean_checks','cert_fail']
            agg[str(p)][arm]={k:sum(sr[str(p)][arm][k] for sr in seed_results)/len(seed_results) for k in keys}
    obs['agg']=agg
    obs['per_seed']=seed_results
    # deterministic replay of seed 9101
    r1=evaluate_seed(9101); r2=evaluate_seed(9101); checks['deterministic']=r1==r2
    p0=agg['0.0']; p01=agg['0.01']; p02=agg['0.02']
    checks['zero_exact']=all(p0[a]['verified_success']>=0.99 and p0[a]['unsound']==0 for a in ['model_only','kernel_abort','kernel_replan'])
    checks['kernel_sound_all']=all(agg[str(p)][a]['unsound']==0 and agg[str(p)][a]['cert_fail']==0 for p in P_VALUES for a in ['kernel_abort','kernel_replan'])
    checks['model_only_exposes_unsound']=p01['model_only']['unsound']>=0.30
    checks['replan_p01_recovery']=(p01['kernel_replan']['verified_success']>=0.85 and p01['kernel_replan']['verified_success']-p01['kernel_abort']['verified_success']>=0.25)
    checks['replan_p02_recovery']=(p02['kernel_replan']['verified_success']>=0.50 and p02['kernel_replan']['verified_success']-p02['kernel_abort']['verified_success']>=0.25)
    checks['abstain_labels']=all(abs(agg[str(p)][a]['verified_success']+agg[str(p)][a]['abstain']-1.0)<1e-9 for p in P_VALUES for a in ['kernel_abort','kernel_replan'])
    # manifest
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    ds_path=ROOT/'data/kernel_gate_0091.json'
    ds={'task':'5-disk Hanoi corrupted transition model planning','p_values':P_VALUES,'seeds':SEEDS,'budget':BUDGET,'n_pairs':len(PAIRS),
        'pairs':[{'start':list(STATES[s]),'goal':list(STATES[g]),'oracle_dist':d} for s,g,d in PAIRS],
        'arms':['model_only','kernel_abort','kernel_replan'],
        'corruption':'each state-action predicted-next independently mispredicted with prob p to a random different state'}
    ds_path.write_text(json.dumps(ds,indent=2,sort_keys=True))
    schema={'task':'kernel-gated replanning and sound abstention under corrupted model graph','p_values':P_VALUES,'seeds':SEEDS,'budget':BUDGET,
            'pairs':'40 fixed 5-disk OOD pairs distance 12..20','arms':['model_only','kernel_abort','kernel_replan'],
            'certificate':'independent oracle replay of all attempt sequences'}
    manifest={'version':'neurosym_v0.0091','runtime':'pure Python stdlib CPU',
      'dataset':{'path':'data/kernel_gate_0091.json','sha256':sha(ds_path),'bytes':ds_path.stat().st_size},
      'source_sha256':sha(ROOT/'tools/run_kernel_gate_bench.py'),
      'base_source_sha256':sha(ROOT/'tools/run_transfer_bench.py'),
      'feature_schema':schema,'feature_schema_sha256':sha_obj(schema)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'kernel_gate_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=all([manifest['dataset']['sha256']==sha(ds_path),manifest['source_sha256']==sha(ROOT/'tools/run_kernel_gate_bench.py'),
      manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'})])
    ok=all(v is True for v in checks.values()); obs['elapsed_s']=round(time.time()-t0,2)
    audit={'version':'neurosym_v0.0091','runtime':'pure Python stdlib CPU','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'kernel_gate_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSKG checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    for p in ['0.0','0.005','0.01','0.02','0.05']:
        print('p',p,'model_unsound',round(agg[p]['model_only']['unsound'],3),'abort',round(agg[p]['kernel_abort']['verified_success'],3),
              'replan',round(agg[p]['kernel_replan']['verified_success'],3),'replan_chk',round(agg[p]['kernel_replan']['mean_checks'],2),
              'unsound_k',round(agg[p]['kernel_replan']['unsound'],3),round(agg[p]['kernel_abort']['unsound'],3))
    print('NSKG elapsed',obs['elapsed_s'],'pairs',len(PAIRS))
    print('G-NS-KERNEL-GATE-0091','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
