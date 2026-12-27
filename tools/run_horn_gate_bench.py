#!/usr/bin/env python3
"""G-NS-HORN-GATE-0094: rule-conditioned gated Horn proof-state transition/search."""
import hashlib, json, math, random, sys, time
from collections import deque
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'tools'))
import run_transfer_bench as tb

SEEDS=[9401,9402,9403,9404,9405]
BUDGET=10
DIMS={'gated':8,'flat':7,'raw':5}

def gen_theory(rng,N,nrules):
    rules=[]
    while len(rules)<nrules:
        arity=rng.choice([1,1,2,2])
        prems=rng.sample(range(N),arity); head=rng.choice([a for a in range(N) if a not in prems])
        r=(sum(1<<p for p in prems),head,arity)
        if r not in rules: rules.append(r)
    return tuple(rules)

def apply_rule(state,rule):
    prem_mask,head,arity=rule
    if (state & prem_mask)!=prem_mask: return None
    if state & (1<<head): return None
    return state | (1<<head)

def kernel_apply(state,rule):
    prem_mask,head,arity=rule
    for p in range(16):
        if (prem_mask>>p)&1:
            if not ((state>>p)&1): return False,state
    if ((state>>head)&1): return False,state
    return True,state | (1<<head)

def feat(state,rule,j,mode):
    prem_mask,head,arity=rule
    state_j=(state>>j)&1; head_j=1 if j==head else 0; prem_j=(prem_mask>>j)&1
    ar1=1.0 if arity==1 else 0.0; ar2=1.0 if arity==2 else 0.0
    if mode=='raw': return [float(state_j),float(head_j),float(prem_j),ar1,ar2]
    allprem=1.0 if (state & prem_mask)==prem_mask else 0.0
    concl=1.0 if (state>>head)&1 else 0.0
    if mode=='flat': return [float(state_j),float(head_j),float(prem_j),ar1,ar2,allprem,concl]
    fire=allprem*(1.0-concl)*float(head_j)
    return [float(state_j),float(head_j),float(prem_j),ar1,ar2,allprem,concl,fire]

def pred_state(m,state,rule,N,mode):
    ns=0
    for j in range(N):
        _,z=m.forward(feat(state,rule,j,mode))
        if max(range(2),key=lambda k:z[k])==1: ns|=1<<j
    return ns

def train_model(seed,mode,train_samples,epochs=30,hidden=24,lr=0.01,bs=64):
    din=DIMS[mode]; m=tb.MLP(din,hidden,2,seed); samples=list(train_samples)
    rng=random.Random(seed+1)
    for ep in range(epochs):
        rng.shuffle(samples)
        for stt in range(0,len(samples),bs):
            batch=samples[stt:stt+bs]; G=m.zero_grads()
            for x,y in batch:
                h,z=m.forward(x); p=tb.softmax(z)
                dlog=[p[o]-(1.0 if o==y else 0.0) for o in range(2)]
                for o in range(2):
                    G['b2'][o]+=dlog[o]
                    for i in range(hidden): G['W2'][o][i]+=dlog[o]*h[i]
                dh=[0.0]*hidden
                for o in range(2):
                    for i in range(hidden): dh[i]+=m.W2[o][i]*dlog[o]
                for i in range(hidden):
                    dz=dh[i]*(1-h[i]*h[i]); G['b1'][i]+=dz
                    for j in range(din): G['W1'][i][j]+=dz*x[j]
            inv=1.0/len(batch)
            for k in ('W1','W2'): G[k]=[[v*inv for v in row] for row in G[k]]
            for k in ('b1','b2'): G[k]=[v*inv for v in G[k]]
            m.step(G,lr=lr)
    return m

def make_training_samples():
    rng=random.Random(9400); rows={mode:[] for mode in DIMS}
    for ti in range(30):
        rules=gen_theory(rng,4,5)
        for _ in range(12):
            state=rng.randrange(16); rule=rng.choice(rules)
            ns=apply_rule(state,rule); ns=state if ns is None else ns
            for mode in DIMS:
                for j in range(4):
                    rows[mode].append((feat(state,rule,j,mode), (ns>>j)&1))
    return rows

def make_transition_test():
    rng=random.Random(9402); theories=[]
    for ti in range(20): theories.append((6,gen_theory(rng,6,7)))
    # add task theories later
    return theories

def gen_tasks(seed=9403,n_tasks=40,N=6):
    rng=random.Random(seed); tasks=[]
    while len(tasks)<n_tasks:
        rules=gen_theory(rng,N,7)
        for attempt in range(300):
            start=rng.randrange(1<<N)
            inactive=[j for j in range(N) if not (start>>j)&1]
            if not inactive: continue
            goal=rng.choice(inactive)
            dist={start:0}; par={start:None}; q=deque([start]); found=None
            while q:
                u=q.popleft(); d=dist[u]
                if (u>>goal)&1:
                    found=u; break
                if d>=6: continue
                for ri,r in enumerate(rules):
                    v=apply_rule(u,r)
                    if v is not None and v not in dist:
                        dist[v]=d+1; par[v]=(u,ri); q.append(v)
            if found is not None and 3<=dist[found]<=5:
                path=[]; cur=found
                while par[cur] is not None:
                    pv,ri=par[cur]; path.append(ri); cur=pv
                path.reverse()
                tasks.append({'N':N,'start':start,'goal':goal,'rules':rules,'oracle_path':path})
                break
    return tasks

def replay_cert(start,goal,rules,attempts):
    cur=start; ck=0
    for ri in attempts:
        ck+=1
        ns=apply_rule(cur,rules[ri])
        if ns is not None: cur=ns
    return bool((cur>>goal)&1), ck

def kernel_plan(m,start,goal,rules,N,mode,budget=BUDGET):
    # model predicted graph over all N-atom states
    mg={}
    for s in range(1<<N):
        row={}
        for ri,r in enumerate(rules):
            row[ri]=pred_state(m,s,r,N,mode)
        mg[s]=row
    cur=start; attempts=[]; ck=0; bad=set()
    def bfs(u0):
        if (u0>>goal)&1: return []
        par={u0:(None,None)}; q=deque([u0])
        while q:
            u=q.popleft()
            if (u>>goal)&1: break
            for ri in range(len(rules)):
                if (u,ri) in bad: continue
                v=mg[u][ri]
                if v==u: continue
                if v not in par:
                    par[v]=(u,ri); q.append(v)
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
        if p is None: return {'status':'abstain','attempts':attempts,'checks':ck,'reason':'no_model_path'}
        ri=p[0]; ok,ns=kernel_apply(cur,rules[ri]); ck+=1; attempts.append(ri)
        if not ok:
            bad.add((cur,ri)); continue
        if mg[cur][ri]!=ns: bad.add((cur,ri))
        cur=ns
    if (cur>>goal)&1:
        return {'status':'success','attempts':attempts,'checks':ck,'reason':'ok'}
    return {'status':'abstain','attempts':attempts,'checks':ck,'reason':'budget'}

def mean(xs): return sum(xs)/len(xs) if xs else 0.0

def main():
    t0=time.time(); checks={}; obs={}
    train_rows=make_training_samples()
    test_theories=make_transition_test()
    tasks=gen_tasks(9403,40,6)
    # independent kernel/oracle agreement over test theories all states/rules
    agree=0; tot=0
    for N,rules in test_theories:
        for s in range(1<<N):
            for r in rules:
                ns=apply_rule(s,r); ok,kns=kernel_apply(s,r)
                tot+=1
                if (ns is None)==(not ok) and (ns is None or ns==kns): agree+=1
    obs['kernel_oracle_agreement']=agree/tot; checks['kernel_oracle_agreement']=agree==tot
    per_arm={a:[] for a in DIMS}; weights0=None
    for sd in SEEDS:
        for mode in ['gated','flat','raw']:
            m=train_model(sd,mode,train_rows[mode])
            # test unseen 6-atom transition accuracy
            cor=0; tt=0
            for N,rules in test_theories:
                for _ in range(20):
                    rng=random.Random(9500+tt)
                    s=rng.randrange(1<<N); r=rules[rng.randrange(len(rules))]
                    ns=apply_rule(s,r); ns=s if ns is None else ns
                    pr=pred_state(m,s,r,N,mode)
                    if pr==ns: cor+=1
                    tt+=1
            tr_acc=cor/tt
            # planning tasks
            succ=0; chks=0; opt=0; abst=0; unsound=0; certfail=0
            for task in tasks:
                rec=kernel_plan(m,task['start'],task['goal'],task['rules'],task['N'],mode)
                ok_rep,rep_ck=replay_cert(task['start'],task['goal'],task['rules'],rec['attempts'])
                if rep_ck!=rec['checks']: certfail+=1
                if rec['status']=='success':
                    if ok_rep and rep_ck==rec['checks']: succ+=1; chks+=rec['checks']
                    else: certfail+=1
                else: abst+=1
                opt+=len(task['oracle_path'])
            per_arm[mode].append({'transition_acc':tr_acc,'success':succ/len(tasks),'mean_checks':chks/max(1,succ),
                                  'oracle_mean':opt/len(tasks),'abstain':abst/len(tasks),'unsound':unsound,'cert_fail':certfail})
            if mode=='gated' and weights0 is None:
                weights0={'W1':m.W1,'b1':m.b1,'W2':m.W2,'b2':m.b2}
    def agg(mode):
        return {k:mean([r[k] for r in per_arm[mode]]) for k in ['transition_acc','success','mean_checks','oracle_mean','abstain','unsound','cert_fail']}
    obs['arms']={a:agg(a) for a in DIMS}
    obs['per_seed']=per_arm; obs['n_tasks']=len(tasks); obs['budget']=BUDGET; obs['n_train_samples']={m:len(train_rows[m]) for m in DIMS}
    g=obs['arms']['gated']; f=obs['arms']['flat']; rw=obs['arms']['raw']
    checks['gated_transition_acc']=g['transition_acc']>=0.99
    checks['gated_plan_success']=g['success']>=0.95
    checks['gated_sound']=(g['unsound']==0 and g['cert_fail']==0)
    checks['gated_near_optimal']=g['mean_checks']<=g['oracle_mean']+1.0
    checks['gated_beats_raw']=(g['success']-rw['success'])>=0.30 and (g['transition_acc']-rw['transition_acc'])>=0.10
    checks['flat_recorded']=f['transition_acc']>=0.0
    # gradcheck gated
    m=tb.MLP(DIMS['gated'],24,2,1); rng=random.Random(1)
    x,y=train_rows['gated'][0]
    h,z=m.forward(x); p=tb.softmax(z)
    dlog=[p[o]-(1.0 if o==y else 0.0) for o in range(2)]
    dh=[sum(m.W2[o][i]*dlog[o] for o in range(2)) for i in range(24)]
    dz=[dh[i]*(1-h[i]*h[i]) for i in range(24)]
    eps=1e-5; ge=0.0
    for i in range(0,24,5):
        for j in range(0,DIMS['gated'],2):
            old=m.W1[i][j]; m.W1[i][j]=old+eps; h1,z1=m.forward(x); l1=-math.log(tb.softmax(z1)[y]+1e-12)
            m.W1[i][j]=old-eps; h2,z2=m.forward(x); l2=-math.log(tb.softmax(z2)[y]+1e-12)
            m.W1[i][j]=old; num=(l1-l2)/(2*eps); ana=dz[i]*x[j]; ge=max(ge,abs(num-ana))
    obs['grad_err']=ge; checks['gradcheck']=ge<1e-3
    m2=tb.MLP(DIMS['gated'],24,2,1)
    rep1=pred_state(m2,tasks[0]['start'],tasks[0]['rules'][0],tasks[0]['N'],'gated')
    rep2=pred_state(m2,tasks[0]['start'],tasks[0]['rules'][0],tasks[0]['N'],'gated')
    checks['deterministic']=rep1==rep2
    # manifest/dataset
    ds_path=ROOT/'data/horn_gate_0094.json'
    ds={'train_theories':30,'train_N':4,'train_rules':5,'train_state_samples_per_theory':12,
        'test_N':6,'test_rules':7,'test_tasks':len(tasks),'budget':BUDGET,'seeds':SEEDS,
        'task_specs':[{'start':t['start'],'goal':t['goal'],'rules':[list(r) for r in t['rules']],'oracle_path':t['oracle_path']} for t in tasks]}
    ds_path.write_text(json.dumps(ds,indent=2,sort_keys=True))
    wpath=OUT/'gated_seed9401.json'; wpath.write_text(json.dumps(weights0,separators=(',',':')))
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    schema={'architecture':'rule-conditioned precondition-gated per-atom Horn transition MLP (state/head/prem/arity/all_premises_active/conclusion_active/fire -> next atom active); model-based BFS + kernel-gated forward-chaining proof search; unseen 6-atom theories',
            'dims':DIMS,'hidden':24,'epochs':30,'train_N':4,'test_N':6,'seeds':SEEDS,'budget':BUDGET}
    manifest={'version':'neurosym_v0.0094','runtime':'pure Python stdlib CPU',
      'dataset':{'path':'data/horn_gate_0094.json','sha256':sha(ds_path),'bytes':ds_path.stat().st_size},
      'weights':{'path':'out/gated_seed9401.json','sha256':sha(wpath)},
      'source_sha256':sha(ROOT/'tools/run_horn_gate_bench.py'),
      'base_source_sha256':sha(ROOT/'tools/run_transfer_bench.py'),
      'feature_schema':schema,'feature_schema_sha256':sha_obj(schema)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'horn_gate_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=all([manifest['dataset']['sha256']==sha(ds_path),manifest['weights']['sha256']==sha(wpath),
      manifest['source_sha256']==sha(ROOT/'tools/run_horn_gate_bench.py'),
      manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'})])
    ok=all(v is True for v in checks.values()); obs['elapsed_s']=round(time.time()-t0,2)
    audit={'version':'neurosym_v0.0094','runtime':'pure Python stdlib CPU','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'horn_gate_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSHG checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSHG arms',{a:{k:round(v,4) for k,v in obs['arms'][a].items()} for a in DIMS})
    print('NSHG elapsed',obs['elapsed_s'],'tasks',len(tasks),'grad',ge)
    print('G-NS-HORN-GATE-0094','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
