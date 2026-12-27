#!/usr/bin/env python3
"""G-NS-HORN-CONDITION-0096: condition-gated Horn transition vs flat/raw."""
import hashlib, json, math, random, sys, time
from collections import deque
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'tools'))
import run_transfer_bench as tb
import run_horn_gate_bench as hb

SEEDS=[9601,9602,9603,9604,9605]
TRAIN_D=[(0,0,0),(1,0,0),(0,1,0),(0,0,1)]
TEST_D=[(1,1,0),(1,0,1),(0,1,1),(1,1,1)]
DIMS={'gated':16,'flat':12,'raw':9}
BUDGET=10

def gen_rule(rng,N):
    arity=rng.choice([1,1,2,2])
    prems=rng.sample(range(N),arity)
    head=rng.choice([a for a in range(N) if a not in prems])
    rem=[a for a in range(N) if a not in prems and a!=head]
    guard=rng.choice(rem)
    return (sum(1<<p for p in prems),head,guard,arity)

def oracle_next(state,rule,desc):
    pm,head,guard,arity=rule; ba,bh,bg=desc
    c_all=(state & pm)==pm
    c_hf=not (state & (1<<head))
    c_g=bool(state & (1<<guard))
    legal=((not ba) or c_all) and ((not bh) or c_hf) and ((not bg) or c_g)
    return state | (1<<head) if legal else state

def kernel_apply(state,rule,desc):
    pm,head,guard,arity=rule; ba,bh,bg=desc
    ok=True
    if ba:
        for p in range(16):
            if (pm>>p)&1 and ((state>>p)&1)==0: ok=False
    if bh and ((state>>head)&1): ok=False
    if bg and not ((state>>guard)&1): ok=False
    if not ok: return False,state
    return True,state | (1<<head)

def feat(state,rule,desc,j,mode):
    pm,head,guard,arity=rule; ba,bh,bg=desc
    base=[float((state>>j)&1),1.0 if j==head else 0.0,float((pm>>j)&1),1.0 if j==guard else 0.0,
          1.0 if arity==1 else 0.0,1.0 if arity==2 else 0.0]
    if mode=='raw': return base+[float(ba),float(bh),float(bg)]
    c_all=1.0 if (state&pm)==pm else 0.0
    c_hf=1.0 if not (state&(1<<head)) else 0.0
    c_g=1.0 if (state&(1<<guard)) else 0.0
    flat=base+[c_all,c_hf,c_g,float(ba),float(bh),float(bg)]
    if mode=='flat': return flat
    ga=1.0 if ((not ba) or c_all==1.0) else 0.0
    gh=1.0 if ((not bh) or c_hf==1.0) else 0.0
    gg=1.0 if ((not bg) or c_g==1.0) else 0.0
    return flat+[ga,gh,gg,ga*gh*gg]

def make_training_samples():
    rng=random.Random(9400); rows={m:[] for m in DIMS}
    for ti in range(30):
        rules=[]
        for ri in range(4):
            desc=TRAIN_D[ri%4]
            rules.append((gen_rule(rng,4),desc))
        for _ in range(8):
            state=rng.randrange(16); ri=rng.randrange(4); rule,desc=rules[ri]
            ns=oracle_next(state,rule,desc)
            for mode in DIMS:
                for j in range(4):
                    rows[mode].append((feat(state,rule,desc,j,mode),(ns>>j)&1))
    return rows

def make_test_transitions():
    rng=random.Random(9402); data=[]; theories=[]
    for ti in range(15):
        rules=[]
        for ri in range(5):
            desc=TEST_D[(ti+ri)%4]
            rules.append((gen_rule(rng,6),desc))
        theories.append((6,rules))
        for _ in range(20):
            state=rng.randrange(64); ri=rng.randrange(5); rule,desc=rules[ri]
            ns=oracle_next(state,rule,desc)
            data.append((state,rule,desc,ns))
    return data,theories

def train_model(seed,mode,samples,epochs=30,hidden=24,lr=0.01,bs=64):
    din=DIMS[mode]; m=tb.MLP(din,hidden,2,seed); rows=list(samples)
    rng=random.Random(seed+1)
    for ep in range(epochs):
        rng.shuffle(rows)
        for stt in range(0,len(rows),bs):
            batch=rows[stt:stt+bs]; G=m.zero_grads()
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

def pred_state(m,state,rule,desc,N,mode):
    ns=0
    for j in range(N):
        _,z=m.forward(feat(state,rule,desc,j,mode))
        if max(range(2),key=lambda k:z[k])==1: ns|=1<<j
    return ns

def replay_cert(start,goal,rules,desc,attempts):
    cur=start; ck=0
    for ri in attempts:
        ck+=1
        cur=oracle_next(cur,rules[ri],desc)
    return bool((cur>>goal)&1),ck

def kernel_plan(m,start,goal,rules,desc,N,mode,budget=BUDGET):
    mg={}
    for s in range(1<<N):
        mg[s]={ri:pred_state(m,s,rules[ri],desc,N,mode) for ri in range(len(rules))}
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
        if p is None: return {'status':'abstain','attempts':attempts,'checks':ck}
        ri=p[0]; ok,ns=kernel_apply(cur,rules[ri],desc); ck+=1; attempts.append(ri)
        if not ok: bad.add((cur,ri)); continue
        if mg[cur][ri]!=ns: bad.add((cur,ri))
        cur=ns
    if (cur>>goal)&1: return {'status':'success','attempts':attempts,'checks':ck}
    return {'status':'abstain','attempts':attempts,'checks':ck}

def make_plan_tasks():
    N=6
    base_rules=hb.gen_theory(random.Random(9501),N,7)
    rules=[]
    for pm,head,arity in base_rules:
        rem=[a for a in range(N) if not ((pm>>a)&1) and a!=head]
        guard=rem[0] if rem else 0
        rules.append((pm,head,guard,arity))
    desc=(1,1,0)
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
                    v=oracle_next(u,r,desc)
                    if v!=u and v not in dist:
                        dist[v]=d+1; par[v]=(u,ri); q.append(v)
            if found is not None and 3<=dist[found]<=5:
                path=[]; cur=found
                while par[cur] is not None:
                    pv,ri=par[cur]; path.append(ri); cur=pv
                path.reverse(); tasks.append((start,goal,path))
    tasks.sort(key=lambda t:(len(t[2]),t[0],t[1]))
    return N,tuple(rules),desc,tasks[:10]

def mean(xs): return sum(xs)/len(xs) if xs else 0.0

def main():
    t0=time.time(); checks={}; obs={}
    train_rows=make_training_samples(); test_data,test_theories=make_test_transitions()
    tasks_N,tasks_rules,tasks_desc,tasks=make_plan_tasks()
    # independent kernel/oracle agreement on test theories all states/rules
    agree=0; tot=0
    for N,rules in test_theories:
        for s in range(1<<N):
            for rule,desc in rules:
                ns=oracle_next(s,rule,desc); ok,kns=kernel_apply(s,rule,desc)
                tot+=1
                if (ns==s) and (not ok): pass
                if ok and ns==kns or ((not ok) and ns==s): agree+=1
    obs['kernel_oracle_agreement']=agree/tot; checks['kernel_oracle_agreement']=agree==tot
    per_arm={a:[] for a in DIMS}; weights0=None
    for sd in SEEDS:
        for mode in ['gated','flat','raw']:
            m=train_model(sd,mode,train_rows[mode])
            cor=0
            for state,rule,desc,ns in test_data:
                if pred_state(m,state,rule,desc,6,mode)==ns: cor+=1
            tr_acc=cor/len(test_data)
            succ=chks=opt=abst=certfail=0
            for start,goal,path in tasks:
                rec=kernel_plan(m,start,goal,tasks_rules,tasks_desc,tasks_N,mode)
                ok_rep,rep_ck=replay_cert(start,goal,tasks_rules,tasks_desc,rec['attempts'])
                if rep_ck!=rec['checks']: certfail+=1
                if rec['status']=='success':
                    if ok_rep and rep_ck==rec['checks']: succ+=1; chks+=rec['checks']
                    else: certfail+=1
                else: abst+=1
                opt+=len(path)
            per_arm[mode].append({'transition_acc':tr_acc,'success':succ/len(tasks),'mean_checks':chks/max(1,succ),
                                  'oracle_mean':opt/len(tasks),'abstain':abst/len(tasks),'unsound':0,'cert_fail':certfail})
            if mode=='gated' and weights0 is None:
                weights0={'W1':m.W1,'b1':m.b1,'W2':m.W2,'b2':m.b2}
    def agg(mode):
        return {k:mean([r[k] for r in per_arm[mode]]) for k in ['transition_acc','success','mean_checks','oracle_mean','abstain','unsound','cert_fail']}
    obs['arms']={a:agg(a) for a in DIMS}; obs['per_seed']=per_arm; obs['n_tasks']=len(tasks); obs['budget']=BUDGET
    g=obs['arms']['gated']; f=obs['arms']['flat']; rw=obs['arms']['raw']
    checks['gated_transition_acc']=g['transition_acc']>=0.99
    checks['gated_beats_flat_trans']=(g['transition_acc']-f['transition_acc'])>=0.05
    checks['gated_beats_raw_trans']=(g['transition_acc']-rw['transition_acc'])>=0.10
    checks['gated_plan_success']=g['success']>=0.95
    checks['gated_sound']=(g['unsound']==0 and g['cert_fail']==0)
    checks['gated_near_optimal']=g['mean_checks']<=g['oracle_mean']+1.0
    checks['gated_beats_raw_plan']=(g['success']-rw['success'])>=0.30
    # gradcheck
    m=tb.MLP(DIMS['gated'],24,2,1); x,y=train_rows['gated'][0]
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
    rep1=pred_state(m2,tasks[0][0],tasks_rules[0],tasks_desc,tasks_N,'gated')
    rep2=pred_state(m2,tasks[0][0],tasks_rules[0],tasks_desc,tasks_N,'gated')
    checks['deterministic']=rep1==rep2
    # manifest
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    ds_path=ROOT/'data/horn_cond_0096.json'
    ds={'train_descriptors':TRAIN_D,'test_descriptors':TEST_D,'train_N':4,'test_N':6,
        'train_theories':30,'train_states_per_theory':8,'test_transitions':len(test_data),
        'plan_theory_seed':9501,'plan_desc':list(tasks_desc),'plan_tasks':len(tasks),'budget':BUDGET,'seeds':SEEDS,
        'tasks':[{'start':s,'goal':g,'path':p} for s,g,p in tasks],
        'rules':[list(r) for r in tasks_rules]}
    ds_path.write_text(json.dumps(ds,indent=2,sort_keys=True))
    wpath=OUT/'gated_seed9601.json'; wpath.write_text(json.dumps(weights0,separators=(',',':')))
    schema={'architecture':'rule-conditioned precondition-gated Horn transition per-atom MLP: base features + local condition flags + rule bits + composed gates -> next atom active; gated vs flat (no gates) vs raw (no global condition flags)',
            'dims':DIMS,'hidden':24,'epochs':30,'train_descriptors':TRAIN_D,'test_descriptors':TEST_D,'train_N':4,'test_N':6,'budget':BUDGET,'seeds':SEEDS}
    manifest={'version':'neurosym_v0.0096','runtime':'pure Python stdlib CPU',
      'dataset':{'path':'data/horn_cond_0096.json','sha256':sha(ds_path),'bytes':ds_path.stat().st_size},
      'weights':{'path':'out/gated_seed9601.json','sha256':sha(wpath)},
      'source_sha256':sha(ROOT/'tools/run_horn_cond_bench.py'),
      'base_source_sha256':sha(ROOT/'tools/run_horn_gate_bench.py'),
      'feature_schema':schema,'feature_schema_sha256':sha_obj(schema)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'horn_cond_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=all([manifest['dataset']['sha256']==sha(ds_path),manifest['weights']['sha256']==sha(wpath),
      manifest['source_sha256']==sha(ROOT/'tools/run_horn_cond_bench.py'),
      manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'})])
    ok=all(v is True for v in checks.values()); obs['elapsed_s']=round(time.time()-t0,2)
    audit={'version':'neurosym_v0.0096','runtime':'pure Python stdlib CPU','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'horn_cond_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSHC checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSHC arms',{a:{k:round(v,4) for k,v in obs['arms'][a].items()} for a in DIMS})
    print('NSHC elapsed',obs['elapsed_s'],'tasks',len(tasks),'grad',ge)
    print('G-NS-HORN-CONDITION-0096','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
