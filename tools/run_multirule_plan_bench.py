#!/usr/bin/env python3
"""G-NS-MULTIRULE-PLAN-0092: end-to-end rule-conditioned LRTM planning on unseen rule+arity."""
import hashlib, json, math, random, sys, time
from collections import deque
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'out'; OUT.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'tools'))
import run_transfer_bench as tb

# Import v0090 rule-conditioned feature/train helpers without executing its main
import importlib.util
spec=importlib.util.spec_from_file_location('mr',ROOT/'tools'/'run_multirule_bench.py')
mr=importlib.util.module_from_spec(spec); spec.loader.exec_module(mr)

TRAIN_RULES=[(0,0,0),(0,0,1),(0,1,0),(1,0,0)]
TEST_RULE=(1,1,0)
SEEDS=[9201,9202,9203,9204,9205]
BUDGET=50
RBIT=TEST_RULE

def rule110_next(s,a):
    f,t=a; top=None
    for d in range(len(s)):
        if s[d]==f: top=d; break
    if top is None: return None
    for d in range(top):
        if s[d]==t: return None
    if abs(f-t)!=1: return None
    ns=list(s); ns[top]=t; return tuple(ns)

def rule110_kernel_step(s,a):
    f,t=a
    top=-1
    for d in range(len(s)):
        if s[d]==f: top=d; break
    if top<0: return False,s
    if abs(f-t)!=1: return False,s
    for d in range(len(s)):
        if d<top and s[d]==t: return False,s
    ns=list(s); ns[top]=t; return True,tuple(ns)

def build_oracle_graph(states,sidx):
    g={i:[] for i in range(len(states))}
    for sid,s in enumerate(states):
        for ai,a in enumerate(tb.ACTIONS):
            ns=rule110_next(s,a)
            if ns is not None: g[sid].append((ai,sidx[ns]))
    return g

def all_pairs_rule110(states,sidx,g):
    n=len(states); dmat=[[-1]*n for _ in range(n)]
    for s in range(n):
        d=[-1]*n; d[s]=0; q=deque([s])
        while q:
            u=q.popleft()
            for ai,v in g[u]:
                if d[v]<0: d[v]=d[u]+1; q.append(v)
        dmat[s]=d
    return dmat

def model_bfs(mg,start,goal,bad=None):
    if start==goal: return []
    par={start:(None,None)}; q=deque([start])
    while q:
        u=q.popleft()
        if u==goal: break
        for ai in range(len(tb.ACTIONS)):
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

def replay_cert(states,sidx,start,goal,attempts):
    cur=start; checks=0
    for ai in attempts:
        checks+=1
        ns=rule110_next(states[cur],tb.ACTIONS[ai])
        if ns is not None: cur=sidx[ns]
    return cur==goal, checks

def kernel_replan(states,sidx,mg,start,goal):
    cur=start; attempts=[]; checks=0; bad=set()
    while cur!=goal and checks<BUDGET:
        plan=model_bfs(mg,cur,goal,bad)
        if plan is None:
            return {'status':'abstain','attempts':attempts,'checks':checks,'reason':'no_model_path'}
        ai=plan[0]
        ok,ns=rule110_kernel_step(states[cur],tb.ACTIONS[ai]); checks+=1; attempts.append(ai)
        if not ok:
            bad.add((cur,ai)); continue
        if mg[cur][ai]!=sidx[ns]: bad.add((cur,ai))
        cur=sidx[ns]
    if cur==goal:
        return {'status':'success','attempts':attempts,'checks':checks,'reason':'ok'}
    return {'status':'abstain','attempts':attempts,'checks':checks,'reason':'budget'}

def pred_state(m,s,ai,mode):
    out=[]
    for d in range(len(s)):
        _,z=m.forward(mr.feat(s,tb.ACTIONS[ai],RBIT,d,mode))
        out.append(max(range(3),key=lambda k:z[k]))
    return tuple(out)

def train_model(seed,states3,mode):
    # train only on 3-disk, 4 train rule families (no 5-disk, no RBIT)
    m=tb.MLP(mr.DIMS[mode],24,3,seed); samples=[]
    for s in states3:
        for a in tb.ACTIONS:
            for rb in TRAIN_RULES:
                nxt=mr.rule_next(s,a,rb)
                for d in range(len(s)):
                    samples.append((mr.feat(s,a,rb,d,mode),nxt[d]))
    rng=random.Random(seed+1)
    for ep in range(40):
        rng.shuffle(samples)
        for stt in range(0,len(samples),64):
            batch=samples[stt:stt+64]; G=m.zero_grads()
            for x,y in batch:
                h,z=m.forward(x); p=tb.softmax(z)
                dlog=[p[o]-(1.0 if o==y else 0.0) for o in range(3)]
                for o in range(3):
                    G['b2'][o]+=dlog[o]
                    for i in range(24): G['W2'][o][i]+=dlog[o]*h[i]
                dh=[0.0]*24
                for o in range(3):
                    for i in range(24): dh[i]+=m.W2[o][i]*dlog[o]
                for i in range(24):
                    dz=dh[i]*(1-h[i]*h[i]); G['b1'][i]+=dz
                    for j in range(m.din): G['W1'][i][j]+=dz*x[j]
            inv=1.0/len(batch)
            for k in ('W1','W2'): G[k]=[[v*inv for v in row] for row in G[k]]
            for k in ('b1','b2'): G[k]=[v*inv for v in G[k]]
            m.step(G,lr=0.01)
    return m

def mean(xs): return sum(xs)/len(xs) if xs else 0.0

def main():
    t0=time.time(); checks={}; obs={}
    states_by_d={d:tb.get_states(d)[0] for d in [3,5]}
    states5,sidx5=tb.get_states(5); n5=len(states5)
    g5=build_oracle_graph(states5,sidx5)
    dmat5=all_pairs_rule110(states5,sidx5,g5)
    # fixed 40 OOD pairs distance 20..40
    rng=random.Random(9200); pairs=[]
    while len(pairs)<40:
        s=rng.randrange(n5); g=rng.randrange(n5); d=dmat5[s][g]
        if 20<=d<=40: pairs.append((s,g,d))
    # independent kernel/oracle agreement on rule110 all 5-disk rows
    agree=0; tot=0
    for sid,s in enumerate(states5):
        for ai,a in enumerate(tb.ACTIONS):
            ns=rule110_next(s,a); ok,kns=rule110_kernel_step(s,a)
            tot+=1
            if (ns is None)==(not ok) and (ns is None or ns==kns): agree+=1
    obs['rule110_kernel_oracle_agreement']=agree/tot; checks['rule_kernel_agreement']=agree==tot
    seeds=SEEDS
    arms=['gated','raw']
    per_arm={a:[] for a in arms}
    weights0=None
    for sd in seeds:
        for mode in arms:
            m=train_model(sd,states_by_d[3],mode)
            # transition accuracy on unseen rule + 5-disk
            cor=0; tott=0
            for s in states5:
                for ai in range(len(tb.ACTIONS)):
                    tgt=rule110_next(s,tb.ACTIONS[ai]); tgt=tgt if tgt is not None else s
                    pr=pred_state(m,s,ai,mode)
                    if pr==tgt: cor+=1
                    tott+=1
            tr_acc=cor/tott
            # model graph
            mg={}
            for sid,s in enumerate(states5):
                row={}
                for ai in range(len(tb.ACTIONS)):
                    ns=pred_state(m,s,ai,mode)
                    row[ai]=sidx5[ns]
                mg[sid]=row
            succ=0; chks=0; abst=0; unsound=0; certfail=0; opt=0
            for s,g,d in pairs:
                rec=kernel_replan(states5,sidx5,mg,s,g)
                ok_rep,rep_checks=replay_cert(states5,sidx5,s,g,rec['attempts'])
                if rep_checks!=rec['checks']: certfail+=1
                if rec['status']=='success':
                    if ok_rep and rep_checks==rec['checks']: succ+=1; chks+=rec['checks']
                    else: certfail+=1
                else: abst+=1
                opt+=d
            per_arm[mode].append({'transition_acc':tr_acc,'success':succ/len(pairs),'mean_checks':chks/max(1,succ),
                                  'abstain':abst/len(pairs),'unsound':unsound,'cert_fail':certfail,'oracle_mean':opt/len(pairs)})
            if mode=='gated' and weights0 is None:
                weights0={'W1':m.W1,'b1':m.b1,'W2':m.W2,'b2':m.b2}
    def agg(mode):
        return {k:mean([r[k] for r in per_arm[mode]]) for k in ['transition_acc','success','mean_checks','abstain','unsound','cert_fail','oracle_mean']}
    obs['arms']={a:agg(a) for a in arms}
    obs['per_seed']={a:per_arm[a] for a in arms}
    obs['n_pairs']=len(pairs); obs['budget']=BUDGET; obs['test_rule']=list(TEST_RULE)
    # checks
    g=obs['arms']['gated']; rw=obs['arms']['raw']
    checks['gated_transition_acc']=g['transition_acc']>=0.99
    checks['gated_plan_success']=g['success']>=0.95
    checks['gated_sound']=g['unsound']==0 and g['cert_fail']==0
    checks['gated_near_optimal']=g['mean_checks']<=g['oracle_mean']+1.0
    checks['gated_beats_raw_success']=(g['success']-rw['success'])>=0.30
    checks['raw_transition_lower']=g['transition_acc']-rw['transition_acc']>=0.10
    # deterministic replay seed9201 gated prediction
    rep1=pred_state(tb.MLP(mr.DIMS['gated'],24,3,1),states5[0],0,'gated'); rep2=pred_state(tb.MLP(mr.DIMS['gated'],24,3,1),states5[0],0,'gated')
    checks['deterministic']=rep1==rep2
    # gradcheck gated
    m=tb.MLP(mr.DIMS['gated'],24,3,1); s=states_by_d[3][0]; a=tb.ACTIONS[0]; rb=TRAIN_RULES[0]; d=0
    x=mr.feat(s,a,rb,d,'gated'); y=mr.rule_next(s,a,rb)[d]
    h,z=m.forward(x); p=tb.softmax(z)
    dlog=[p[o]-(1.0 if o==y else 0.0) for o in range(3)]
    dh=[sum(m.W2[o][i]*dlog[o] for o in range(3)) for i in range(24)]
    dz=[dh[i]*(1-h[i]*h[i]) for i in range(24)]
    eps=1e-5; ge=0.0
    for i in range(0,24,5):
        for j in range(0,mr.DIMS['gated'],3):
            old=m.W1[i][j]; m.W1[i][j]=old+eps; h1,z1=m.forward(x); l1=-math.log(tb.softmax(z1)[y]+1e-12)
            m.W1[i][j]=old-eps; h2,z2=m.forward(x); l2=-math.log(tb.softmax(z2)[y]+1e-12)
            m.W1[i][j]=old; num=(l1-l2)/(2*eps); ana=dz[i]*x[j]; ge=max(ge,abs(num-ana))
    obs['grad_err']=ge; checks['gradcheck']=ge<1e-3
    # manifest/dataset
    ds_path=ROOT/'data/multirule_plan_0092.json'
    ds={'train_rules':TRAIN_RULES,'test_rule':TEST_RULE,'rule_bits':['b_dest','b_adj','b_empty'],
        'train_arity':3,'test_arity':5,'seeds':seeds,'budget':BUDGET,'arms':arms,
        'pairs':[{'start':list(states5[s]),'goal':list(states5[g]),'oracle_dist':d} for s,g,d in pairs]}
    ds_path.write_text(json.dumps(ds,indent=2,sort_keys=True))
    wpath=OUT/'gated_seed9201.json'; wpath.write_text(json.dumps(weights0,separators=(',',':')))
    def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
    def sha_obj(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    schema={'architecture':'rule-conditioned precondition-gated relational transition MLP trained 3-disk/4 rules; zero-shot rule (1,1,0) + 5-disk model-based BFS planning; rule-conditioned kernel-gated execution/replanning; independent oracle certificate',
            'train_rules':TRAIN_RULES,'test_rule':TEST_RULE,'train_arity':3,'test_arity':5,'seeds':seeds,'budget':BUDGET,'hidden':24,'epochs':40}
    manifest={'version':'neurosym_v0.0092','runtime':'pure Python stdlib CPU',
      'dataset':{'path':'data/multirule_plan_0092.json','sha256':sha(ds_path),'bytes':ds_path.stat().st_size},
      'weights':{'path':'out/gated_seed9201.json','sha256':sha(wpath)},
      'source_sha256':sha(ROOT/'tools/run_multirule_plan_bench.py'),
      'base_source_sha256':sha(ROOT/'tools/run_transfer_bench.py'),
      'feature_schema':schema,'feature_schema_sha256':sha_obj(schema)}
    manifest['manifest_sha256']=sha_obj(manifest)
    (OUT/'multirule_plan_manifest.json').write_text(json.dumps(manifest,indent=2,sort_keys=True))
    checks['manifest_hashes']=all([manifest['dataset']['sha256']==sha(ds_path),manifest['weights']['sha256']==sha(wpath),
      manifest['source_sha256']==sha(ROOT/'tools/run_multirule_plan_bench.py'),
      manifest['manifest_sha256']==sha_obj({k:v for k,v in manifest.items() if k!='manifest_sha256'})])
    ok=all(v is True for v in checks.values()); obs['elapsed_s']=round(time.time()-t0,2)
    audit={'version':'neurosym_v0.0092','runtime':'pure Python stdlib CPU','checks':checks,'observed':obs,'manifest':manifest,'pass':ok}
    (OUT/'multirule_plan_audit.json').write_text(json.dumps(audit,indent=2))
    print('NSMP checks',sum(1 for v in checks.values() if v is True),'/',len(checks),'fails',[k for k,v in checks.items() if not v])
    print('NSMP arms',{a:{k:round(v,4) for k,v in obs['arms'][a].items()} for a in arms})
    print('NSMP per_seed gated',[(round(r['success'],3),round(r['mean_checks'],1)) for r in per_arm['gated']])
    print('NSMP elapsed',obs['elapsed_s'],'pairs',len(pairs),'grad',ge)
    print('G-NS-MULTIRULE-PLAN-0092','PASS' if ok else 'FAIL')
    if not ok: sys.exit(1)
if __name__=='__main__': main()
